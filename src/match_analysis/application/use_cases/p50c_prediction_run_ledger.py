"""P50C prospective prediction shadow ledger and lifecycle.

Implements a TSL-independent, market-agnostic, prediction-only forward workflow:
  MLB pregame authority
  → unchanged Champion probability
  → immutable prediction freeze
  → authoritative MLB FINAL result
  → prediction evaluation
  → append-only prediction-forward ledger
  → cumulative prediction-forward metrics.

Strictly enforces:
- Pre-first-pitch prediction freeze (timestamp strictly before scheduled start).
- Immutable order-independent fingerprints.
- Complete absence of result fields at freeze time.
- Complete absence of odds, EV, BET/PASS, stake, Kelly, bankroll or market data.
- Duplicate freeze and settlement idempotency.
- Conflicting-FINAL outcome and tamper rejection.
- Append-only ledger accounting.
- Separation of PREDICTION_FORWARD_SAMPLE_COUNT from betting FORWARD_SAMPLE_COUNT.
- Historical rehearsal and synthetic predictions do not increment forward sample count.
- Forward metrics are grouped by market and gameType, never mixed across markets.
- Quotes are read only to count comparable games for the derived summary; no
  prediction or ledger row ever stores them.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...baseball.domain.canonical_utc import parse_canonical_utc
from .p40a_moneyline_paper_bet_pass import (
    P40APredictionRow,
)
from .p44a_normalized_workflow_input import (
    NormalizedPregameInput,
    NormalizedResultRecord,
    load_normalized_pregame_input,
    load_normalized_result_input,
    prediction_row_to_payload,
)



P50C_TASK_ID = "P50C"
P50C_RUN_MANIFEST_SCHEMA = "p50c.prediction_run_manifest.v1"
P50C_SETTLEMENT_SUMMARY_SCHEMA = "p50c.prediction_run_settlement_summary.v1"
P50C_LEDGER_RECORD_SCHEMA = "p50c.forward_prediction_ledger_record.v1"
P50C_FORWARD_SUMMARY_SCHEMA = "p50c.cumulative_forward_prediction_summary.v2"
P50C_REPORT_RELATIVE_PATH = Path("report/p50c_prospective_prediction_shadow_ledger")
PAPER_DECISION_REPORT_RELATIVE_PATH = Path("report/moneyline_paper_decision_v1")
P66A_OFFICIAL_DATE_CORRECTION_SCHEMA = "p66a.official_date_correction.v1"
P66A_OFFICIAL_DATE_CORRECTION_FILENAME = "p66a_official_date_correction_v1.jsonl"
REGULAR_SEASON_GAME_TYPE = "R"
NON_R_MODEL_DOMAIN_STATUS = "POSTSEASON_OR_NON_R_DIAGNOSTIC"

MONEYLINE_MARKET_ID = "moneyline"
UNKNOWN_MARKET_ID = "unknown"
MARKET_LABELS = {MONEYLINE_MARKET_ID: "獨贏", "run_line": "讓分", "total": "大小分"}
GAME_TYPE_LABELS = {
    REGULAR_SEASON_GAME_TYPE: "例行賽",
    **{game_type: f"季後賽（{game_type}）" for game_type in ("F", "D", "L", "W", "P")},
}
# examples/method_loop_v1/README.md: 50 regular-season games with a pregame quote.
MINIMUM_CONCLUSIVE_GAME_COUNT = 50

CLASSIFICATION_HISTORICAL_REHEARSAL = "HISTORICAL_REHEARSAL"
CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION = "PROSPECTIVE_FORWARD_PREDICTION"
VALID_CLASSIFICATIONS = frozenset(
    {
        CLASSIFICATION_HISTORICAL_REHEARSAL,
        CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION,
    }
)

STATE_FROZEN = "FROZEN"
STATE_PARTIALLY_SETTLED = "PARTIALLY_SETTLED"
STATE_SETTLED = "SETTLED"
VALID_LIFECYCLE_STATES = frozenset(
    {
        STATE_FROZEN,
        STATE_PARTIALLY_SETTLED,
        STATE_SETTLED,
    }
)

P50C_CLAIMS = {
    "real_betting": False,
    "odds_or_market_dependent": False,
    "tsl_access": False,
    "ev_or_bet_pass_selection": False,
    "model_retraining": False,
    "calibration_fitting": False,
    "model_promotion": False,
    "threshold_optimization": False,
    "kelly": False,
}

FORBIDDEN_PREGAME_RESULT_FIELDS = frozenset(
    {
        "actual_winner",
        "home_score",
        "away_score",
        "result_observed_at_utc",
        "is_correct",
        "correctness_target",
        "brier_component",
        "log_loss_component",
        "evaluated_at_utc",
        "feedback_identity",
    }
)

FORBIDDEN_PREGAME_BETTING_FIELDS = frozenset(
    {
        "home_decimal_odds",
        "away_decimal_odds",
        "ev_home",
        "ev_away",
        "bet_or_pass",
        "candidate_side",
        "paper_stake_units",
        "paper_stake_convention",
        "bankroll",
        "kelly_fraction",
    }
)


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical_json_bytes(dict(row)) for row in rows)


def _sha256_projection(value: Any) -> str:
    return sha256(_canonical_json_bytes(value)).hexdigest()


def _decimal_text(value: Any) -> str | None:
    if value is None:
        return None
    return format(value, "f") if hasattr(value, "is_finite") else str(value)


def effective_game_type(record: Mapping[str, Any]) -> str:
    """Read stored types strictly; default only absent pre-contract values to R."""
    identity = record.get("game_identity")
    nested = identity.get("game_type") if isinstance(identity, Mapping) else None
    top = record.get("game_type")
    if top is not None and nested is not None and top != nested:
        raise ValueError("P50C_GAME_TYPE_MISMATCH")
    if "game_type" in record:
        value = record["game_type"]
    else:
        game_identity = record.get("game_identity")
        if isinstance(game_identity, Mapping) and "game_type" in game_identity:
            value = game_identity.get("game_type")
        else:
            return REGULAR_SEASON_GAME_TYPE
    if not isinstance(value, str) or not value.strip():
        raise ValueError("P50C_INVALID_GAME_TYPE: expected a non-empty provider value")
    return value


def _prediction_game_type(row: P40APredictionRow) -> str:
    """Return a prediction's type, treating an unset row as legacy R for identity checks."""
    value = row.game_type
    if value is None:
        return REGULAR_SEASON_GAME_TYPE
    if not isinstance(value, str) or not value.strip():
        raise ValueError("P50C_INVALID_GAME_TYPE: expected a non-empty provider value")
    return value


P50C_TEAM_IDENTITY_FIELDS = ("home_team", "away_team", "home_team_code", "away_team_code")


def require_prediction_team_identity(identity: Mapping[str, Any]) -> dict[str, str]:
    """Require actual canonical team names/codes for a fresh prediction freeze."""
    for field in P50C_TEAM_IDENTITY_FIELDS:
        value = identity.get(field)
        if (
            not isinstance(value, str)
            or not value.strip()
            or value != value.strip()
            or value.upper() in ("HOME", "AWAY")
        ):
            raise ValueError(f"P50C_FRESH_TEAM_IDENTITY_REQUIRED: invalid {field}")
    if identity["home_team_code"] == identity["away_team_code"]:
        raise ValueError("P50C_FRESH_TEAM_IDENTITY_REQUIRED: home and away teams must differ")
    return {field: identity[field] for field in P50C_TEAM_IDENTITY_FIELDS}


def _prediction_team_identity(
    row: P40APredictionRow,
    bundle: NormalizedPregameInput,
    market_by_prediction_id: Mapping[str, Any],
) -> dict[str, str]:
    identities = bundle.source_manifest.get("team_identities_by_prediction_row_id", {})
    supplied = identities.get(row.p37_prediction_row_id) if isinstance(identities, Mapping) else None
    market = market_by_prediction_id.get(row.p37_prediction_row_id)
    market_identity = (
        {field: getattr(market, field) for field in P50C_TEAM_IDENTITY_FIELDS}
        if market is not None
        else None
    )
    if supplied is not None:
        if not isinstance(supplied, Mapping):
            raise ValueError("P50C_FRESH_TEAM_IDENTITY_REQUIRED: expected a team identity object")
        identity = require_prediction_team_identity(supplied)
        if market_identity is not None and identity != market_identity:
            raise ValueError("P50C_TEAM_IDENTITY_CONFLICT: prediction and market teams disagree")
        return identity
    # Preserve the original fingerprint projection for exact historical replays.
    return market_identity or {field: "" for field in P50C_TEAM_IDENTITY_FIELDS}


def require_canonical_official_date(value: Any, *, field_name: str = "official_date") -> str:
    """Return one canonical provider date or fail rather than infer it from UTC time."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"P50C_CANONICAL_OFFICIAL_DATE_REQUIRED: {field_name} must be a non-empty string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"P50C_CANONICAL_OFFICIAL_DATE_REQUIRED: {field_name} must use YYYY-MM-DD"
        ) from exc
    if parsed.isoformat() != value:
        raise ValueError(
            f"P50C_CANONICAL_OFFICIAL_DATE_REQUIRED: {field_name} must use YYYY-MM-DD"
        )
    return value


def _duplicate_rejecting_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"file is not valid UTF-8: {path}") from exc
    value = json.loads(text, object_pairs_hook=_duplicate_rejecting_pairs)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"file is not valid UTF-8: {path}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        value = json.loads(stripped, object_pairs_hook=_duplicate_rejecting_pairs)
        if not isinstance(value, dict):
            raise ValueError(f"{path} row {line_number} must be an object")
        rows.append(value)
    return rows


def _ratio(numerator: Decimal, denominator: Decimal) -> Decimal:
    if denominator == Decimal("0"):
        raise ValueError("ratio denominator must not be zero")
    with localcontext() as context:
        context.prec = 50
        return numerator / denominator


def reject_pregame_contamination(row: Mapping[str, Any]) -> None:
    """Ensure pregame row has neither result nor betting/odds fields."""
    found_result = FORBIDDEN_PREGAME_RESULT_FIELDS.intersection(row.keys())
    if found_result:
        raise RuntimeError(
            f"P50C_PREGAME_RESULT_CONTAMINATION_REJECTED: found forbidden result fields: {sorted(found_result)}"
        )
    found_betting = FORBIDDEN_PREGAME_BETTING_FIELDS.intersection(row.keys())
    if found_betting:
        raise RuntimeError(
            f"P50C_PREGAME_BETTING_CONTAMINATION_REJECTED: found forbidden betting fields: {sorted(found_betting)}"
        )


def validate_prediction_run_classification(
    classification: str,
    *,
    prediction_rows: Sequence[NormalizedPredictionRow],
    source_identity: str,
    created_at_utc: str,
) -> None:
    """Enforce temporal rules and classification invariants on prediction freeze."""
    if classification not in VALID_CLASSIFICATIONS:
        raise ValueError(
            f"unknown run classification: {classification!r}, "
            f"must be one of {sorted(VALID_CLASSIFICATIONS)}"
        )

    if not prediction_rows:
        raise ValueError("prediction_rows must not be empty")

    parse_canonical_utc(created_at_utc)

    if classification == CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION:
        if (
            "historical" in source_identity.lower()
            or "rehearsal" in source_identity.lower()
            or "synthetic" in source_identity.lower()
        ):
            raise RuntimeError(
                "P50C_PROSPECTIVE_TEMPORAL_AUTHORITY_INVALID: "
                f"historical/rehearsal source identity {source_identity!r} "
                "cannot be classified as prospective forward prediction"
            )

        earliest_start = min(row.scheduled_start_utc for row in prediction_rows)
        parse_canonical_utc(earliest_start)
        if created_at_utc >= earliest_start:
            raise RuntimeError(
                "P50C_PROSPECTIVE_TEMPORAL_AUTHORITY_INVALID: "
                f"prospective prediction run creation time {created_at_utc} is not strictly before "
                f"earliest scheduled start {earliest_start}"
            )


def canonical_prediction_fingerprint(
    *,
    source_identity: str,
    prediction_rows: Sequence[NormalizedPredictionRow],
    exclusion_rows: Sequence[Mapping[str, Any]],
    source_manifest: Mapping[str, Any],
) -> str:
    """Compute canonical order-independent fingerprint of pregame predictions."""
    prediction_payloads = []
    for row in prediction_rows:
        prediction_payload = prediction_row_to_payload(row)
        game_type = _prediction_game_type(row)
        prediction_payload["game_type"] = game_type
        if game_type == REGULAR_SEASON_GAME_TYPE:
            # R is the legacy default, so adding it must not change historical identity.
            prediction_payload.pop("game_type", None)
        prediction_payloads.append(prediction_payload)
    sorted_predictions = sorted(
        prediction_payloads,
        key=lambda r: (r["scheduled_start_utc"], r["game_number"], r["provider_game_id"]),
    )
    payload = {
        "source_identity": source_identity,
        "predictions": sorted_predictions,
        "exclusions": sorted(
            [dict(r) for r in exclusion_rows],
            key=lambda r: (str(r.get("scheduled_start_utc", "")), str(r.get("provider_game_id", ""))),
        ),
        "source_manifest": dict(source_manifest),
    }
    return _sha256_projection(payload)


def compute_prediction_row_fingerprint(
    row: P40APredictionRow,
    *,
    official_date: str,
    home_team: str = "",
    away_team: str = "",
    home_team_code: str = "",
    away_team_code: str = "",
    model_role: str = "CHAMPION",
) -> str:
    """Compute deterministic SHA-256 fingerprint for one frozen prediction."""
    canonical_official_date = require_canonical_official_date(official_date)
    p_home = row.champion_home_probability
    p_away = Decimal("1") - p_home
    selection = "HOME" if p_home >= Decimal("0.5") else "AWAY"
    payload = {
        "p37_prediction_row_id": row.p37_prediction_row_id,
        "provider_namespace": row.provider_namespace,
        "provider_game_id": row.provider_game_id,
        "game_pk": row.game_pk,
        "game_number": row.game_number,
        "scheduled_start_utc": row.scheduled_start_utc,
        "official_date": canonical_official_date,
        "home_team": home_team or "HOME",
        "away_team": away_team or "AWAY",
        "home_team_code": home_team_code or "HOME",
        "away_team_code": away_team_code or "AWAY",
        "model_role": model_role,
        "model_id": row.champion_model_id,
        "model_fingerprint": row.champion_model_fingerprint,
        "model_probability_source": "calibrated_p_home",
        "p_home": _decimal_text(p_home),
        "p_away": _decimal_text(p_away),
        "selection": selection,
    }
    game_type = _prediction_game_type(row)
    if game_type != REGULAR_SEASON_GAME_TYPE:
        payload["game_type"] = game_type
    return _sha256_projection(payload)


def build_frozen_prediction_record(
    row: P40APredictionRow,
    *,
    run_id: str,
    run_classification: str,
    created_at_utc: str,
    official_date: str,
    home_team: str = "",
    away_team: str = "",
    home_team_code: str = "",
    away_team_code: str = "",
    model_role: str = "CHAMPION",
) -> dict[str, Any]:
    """Construct one immutable pregame prediction record with zero outcome/market fields."""
    canonical_official_date = require_canonical_official_date(official_date)
    row_fp = compute_prediction_row_fingerprint(
        row,
        official_date=canonical_official_date,
        home_team=home_team,
        away_team=away_team,
        home_team_code=home_team_code,
        away_team_code=away_team_code,
        model_role=model_role,
    )
    p_home = row.champion_home_probability
    p_away = Decimal("1") - p_home
    selection = "HOME" if p_home >= Decimal("0.5") else "AWAY"
    confidence = p_home if selection == "HOME" else p_away
    ht = home_team or "HOME"
    at = away_team or "AWAY"
    pred_winner = ht if selection == "HOME" else at
    model_identity = {
        "model_role": model_role,
        "model_id": row.champion_model_id,
        "model_fingerprint": row.champion_model_fingerprint,
        "model_probability_source": "calibrated_p_home",
        "p_home": _decimal_text(p_home),
        "p_away": _decimal_text(p_away),
        "selection": selection,
        "predicted_winner": pred_winner,
        "confidence_probability": _decimal_text(confidence),
    }
    game_type = _prediction_game_type(row)
    if game_type != REGULAR_SEASON_GAME_TYPE:
        model_identity["model_domain_status"] = NON_R_MODEL_DOMAIN_STATUS

    record = {
        "workflow_prediction_id": f"p50c_pred_{row_fp[:32]}",
        "prediction_fingerprint": row_fp,
        "game_identity": {
            "provider_namespace": row.provider_namespace,
            "provider_game_id": row.provider_game_id,
            "game_pk": row.game_pk,
            "game_number": row.game_number,
            "game_type": game_type,
            "scheduled_start_utc": row.scheduled_start_utc,
            "official_date": canonical_official_date,
            "home_team": ht,
            "away_team": at,
            "home_team_code": home_team_code or "HOME",
            "away_team_code": away_team_code or "AWAY",
        },
        "model_identity": model_identity,
        "prediction_authority": {
            "p37_prediction_row_id": row.p37_prediction_row_id,
            "created_at_utc": created_at_utc,
            "run_id": run_id,
            "run_classification": run_classification,
        },
    }
    game_type = _prediction_game_type(row)
    if game_type != REGULAR_SEASON_GAME_TYPE:
        record["game_identity"]["game_type"] = game_type
        record["model_identity"]["model_domain_status"] = NON_R_MODEL_DOMAIN_STATUS
    reject_pregame_contamination(record)
    return record


def compute_deterministic_prediction_run_id(
    *,
    run_classification: str,
    normalized_input_fingerprint: str,
    prediction_bundle_fingerprint: str,
    target_universe: Sequence[Mapping[str, Any]],
) -> str:
    """Derive deterministic logical run identity from immutable pregame prediction authority."""
    payload = {
        "schema_version": P50C_RUN_MANIFEST_SCHEMA,
        "run_classification": run_classification,
        "model_role": "CHAMPION",
        "normalized_input_fingerprint": normalized_input_fingerprint,
        "prediction_bundle_fingerprint": prediction_bundle_fingerprint,
        "target_universe": sorted(
            [
                {
                    "game_pk": row["game_pk"],
                    "game_number": row["game_number"],
                    "provider_game_id": str(row["provider_game_id"]),
                    "p37_prediction_row_id": str(row["p37_prediction_row_id"]),
                }
                for row in target_universe
            ],
            key=lambda item: (item["game_pk"], item["game_number"], item["provider_game_id"]),
        ),
    }
    digest = sha256(_canonical_json_bytes(payload)).hexdigest()
    return f"p50c_run_{digest[:32]}"


@dataclass(frozen=True, slots=True)
class P50CCreateRunResult:
    status: str
    run_id: str
    run_dir: Path
    manifest: dict[str, Any]
    frozen_predictions: tuple[dict[str, Any], ...]
    exclusions: tuple[dict[str, Any], ...]


def _parse_prediction_row_dict(row: Mapping[str, Any]) -> P40APredictionRow:
    normalized = dict(row)
    if "game_type" in normalized and "gameType" in normalized:
        if normalized["game_type"] != normalized["gameType"]:
            raise ValueError("P50C_GAME_TYPE_CONFLICT: game_type and gameType disagree")
    elif "gameType" in normalized:
        normalized["game_type"] = normalized["gameType"]
    if "game_type" in normalized and normalized["game_type"] is None:
        raise ValueError("P50C_INVALID_GAME_TYPE: null is not a legacy missing-field value")
    p_home = Decimal(str(normalized.get("champion_home_probability") or normalized.get("p_home") or "0.5"))
    p_challenger = Decimal(str(normalized.get("challenger_home_probability") or normalized.get("p_home") or "0.5"))
    return P40APredictionRow(
        p37_fold_id=str(normalized.get("p37_fold_id", "fold_0")),
        p37_window=str(normalized.get("p37_window", "window_0")),
        p37_prediction_row_id=str(normalized.get("p37_prediction_row_id") or normalized.get("prediction_row_id") or "0" * 64),
        provider_namespace=str(normalized.get("provider_namespace", "mlb_official")),
        provider_game_id=str(normalized.get("provider_game_id", "")),
        game_pk=int(normalized.get("game_pk", 1)),
        game_number=int(normalized.get("game_number", 1)),
        scheduled_start_utc=str(normalized.get("scheduled_start_utc", "")),
        champion_model_id=str(normalized.get("champion_model_id") or normalized.get("model_id") or "champion_model"),
        champion_model_fingerprint=str(normalized.get("champion_model_fingerprint") or normalized.get("model_fingerprint") or "0" * 64),
        champion_home_probability=p_home,
        challenger_model_id=str(normalized.get("challenger_model_id") or normalized.get("champion_model_id") or "challenger_model"),
        challenger_model_fingerprint=str(normalized.get("challenger_model_fingerprint") or normalized.get("champion_model_fingerprint") or "0" * 64),
        challenger_home_probability=p_challenger,
        game_type=effective_game_type(normalized),
    )


def _preserve_input_team_identities(
    bundle: NormalizedPregameInput,
    raw_predictions: Sequence[Mapping[str, Any]],
) -> NormalizedPregameInput:
    """Carry prediction-only identities through either normalized input representation."""
    identities = dict(bundle.source_manifest.get("team_identities_by_prediction_row_id", {}))
    markets = {market.p37_prediction_row_id: market for market in bundle.market_rows}
    for raw in raw_predictions:
        if not any(field in raw for field in P50C_TEAM_IDENTITY_FIELDS):
            continue
        identity = require_prediction_team_identity(raw)
        prediction_id = _parse_prediction_row_dict(raw).p37_prediction_row_id
        if prediction_id in identities and identities[prediction_id] != identity:
            raise ValueError("P50C_TEAM_IDENTITY_CONFLICT: prediction and source manifest disagree")
        market = markets.get(prediction_id)
        if market is not None:
            if identity != {field: getattr(market, field) for field in P50C_TEAM_IDENTITY_FIELDS}:
                raise ValueError("P50C_TEAM_IDENTITY_CONFLICT: prediction and market teams disagree")
            # Existing market-backed R inputs keep their exact original projection.
            continue
        identities[prediction_id] = identity
    if not identities:
        return bundle
    manifest = dict(bundle.source_manifest)
    manifest["team_identities_by_prediction_row_id"] = dict(sorted(identities.items()))
    return replace(bundle, source_manifest=manifest)


def _load_p50c_pregame_input(
    source: NormalizedPregameInput | str | Path,
) -> tuple[NormalizedPregameInput, bool]:
    """Load input and report whether its prediction rows used legacy missing-type fallback."""
    if isinstance(source, NormalizedPregameInput):
        missing_type = any(row.game_type is None for row in source.prediction_rows)
        if not missing_type:
            return source, False
        legacy_rows = tuple(
            replace(row, game_type=REGULAR_SEASON_GAME_TYPE)
            if row.game_type is None
            else row
            for row in source.prediction_rows
        )
        return replace(source, prediction_rows=legacy_rows), True
    path = Path(source).resolve()
    try:
        normalized_bundle = load_normalized_pregame_input(path)
    except Exception:
        payload = read_json_object(path)
        raw_predictions = payload.get("predictions", [])
        if not raw_predictions:
            raise ValueError(f"no predictions found in pregame input {path}")
        legacy_missing_game_type = any(
            not isinstance(row, Mapping)
            or ("game_type" not in row and "gameType" not in row)
            for row in raw_predictions
        )

        parsed_predictions = []
        source_manifest = dict(payload.get("source_manifest", {}))
        official_dates_by_prediction_id = dict(
            source_manifest.get("official_dates_by_prediction_row_id", {})
        )
        for r in raw_predictions:
            reject_pregame_contamination(r)
            parsed = _parse_prediction_row_dict(r)
            parsed_predictions.append(parsed)
            if "official_date" in r:
                official_date = require_canonical_official_date(
                    r.get("official_date"),
                    field_name=f"prediction {parsed.p37_prediction_row_id} official_date",
                )
                existing = official_dates_by_prediction_id.get(parsed.p37_prediction_row_id)
                if existing is not None and existing != official_date:
                    raise ValueError(
                        "P50C_CANONICAL_OFFICIAL_DATE_CONFLICT: prediction row and source manifest disagree"
                    )
                official_dates_by_prediction_id[parsed.p37_prediction_row_id] = official_date

        if official_dates_by_prediction_id:
            source_manifest["official_dates_by_prediction_row_id"] = dict(
                sorted(official_dates_by_prediction_id.items())
            )

        raw_exclusions = payload.get("exclusions", [])
        exclusions = [dict(x) for x in raw_exclusions] if isinstance(raw_exclusions, list) else []
        for x in exclusions:
            reject_pregame_contamination(x)

        bundle = NormalizedPregameInput(
            source_identity=str(payload.get("source_identity", "P50C_PREDICTION_SOURCE")),
            prediction_rows=tuple(parsed_predictions),
            market_rows=(),
            exclusion_rows=tuple(exclusions),
            source_manifest=source_manifest,
            authority_hashes={},
            p37_summary={},
            p39_summary={},
            p39_source_manifest={},
        )
        return _preserve_input_team_identities(bundle, raw_predictions), legacy_missing_game_type
    return _preserve_input_team_identities(
        normalized_bundle, read_json_object(path).get("predictions", [])
    ), False


def load_p50c_pregame_input(source: NormalizedPregameInput | str | Path) -> NormalizedPregameInput:
    """Load normalized pregame input or a legacy prediction-only bundle for reading."""
    return _load_p50c_pregame_input(source)[0]


def _prediction_official_date(
    row: P40APredictionRow,
    bundle: NormalizedPregameInput,
    market_by_prediction_id: Mapping[str, Any],
    legacy_official_dates: Mapping[str, str] | None = None,
) -> str:
    market_row = market_by_prediction_id.get(row.p37_prediction_row_id)
    if market_row is not None:
        return require_canonical_official_date(
            market_row.official_date,
            field_name=f"market row {row.p37_prediction_row_id} official_date",
        )

    source_dates = bundle.source_manifest.get("official_dates_by_prediction_row_id", {})
    if isinstance(source_dates, Mapping):
        value = source_dates.get(row.p37_prediction_row_id)
        if value is not None:
            return require_canonical_official_date(
                value,
                field_name=f"prediction {row.p37_prediction_row_id} official_date",
            )

    legacy_value = (legacy_official_dates or {}).get(row.p37_prediction_row_id)
    if legacy_value is not None:
        return require_canonical_official_date(
            legacy_value,
            field_name=f"stored legacy prediction {row.p37_prediction_row_id} official_date",
        )

    raise ValueError(
        "P50C_CANONICAL_OFFICIAL_DATE_REQUIRED: provider official_date is missing for "
        f"prediction {row.p37_prediction_row_id}"
    )


def _legacy_official_dates_from_matching_run(
    run_root: Path,
    *,
    normalized_input_fingerprint: str,
    run_classification: str,
    target_universe: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Reuse provider dates only from one stored run with the same legacy input identity."""
    expected_identity = {
        (
            int(row["game_pk"]),
            int(row["game_number"]),
            str(row["provider_game_id"]),
            str(row["p37_prediction_row_id"]),
        )
        for row in target_universe
    }
    if not run_root.is_dir():
        return {}

    matches: list[dict[str, str]] = []
    for run_dir in sorted(run_root.iterdir()):
        manifest_path = run_dir / "run_manifest.json"
        predictions_path = run_dir / "frozen_predictions.jsonl"
        if not run_dir.is_dir() or not manifest_path.is_file() or not predictions_path.is_file():
            continue
        try:
            manifest = read_json_object(manifest_path)
            if (
                manifest.get("normalized_input_fingerprint") != normalized_input_fingerprint
                or manifest.get("run_classification") != run_classification
            ):
                continue
            frozen_predictions = read_jsonl_objects(predictions_path)
            dates: dict[str, str] = {}
            stored_identity = set()
            for prediction in frozen_predictions:
                game = prediction.get("game_identity")
                authority = prediction.get("prediction_authority")
                if not isinstance(game, Mapping) or not isinstance(authority, Mapping):
                    dates = {}
                    break
                prediction_id = str(authority.get("p37_prediction_row_id") or "")
                official_date = require_canonical_official_date(
                    game.get("official_date"),
                    field_name=f"stored legacy prediction {prediction_id} official_date",
                )
                dates[prediction_id] = official_date
                stored_identity.add(
                    (
                        int(game["game_pk"]),
                        int(game["game_number"]),
                        str(game["provider_game_id"]),
                        prediction_id,
                    )
                )
            if stored_identity == expected_identity and len(dates) == len(expected_identity):
                matches.append(dates)
        except (KeyError, OSError, TypeError, ValueError):
            continue

    if len(matches) > 1:
        raise RuntimeError("P50C_LEGACY_OFFICIAL_DATE_AUTHORITY_AMBIGUOUS")
    return matches[0] if matches else {}


def _legacy_regular_game_type_projection(value: Any) -> Any:
    """Ignore only explicit R tokens when comparing against pre-contract run rows."""
    if isinstance(value, Mapping):
        return {
            key: _legacy_regular_game_type_projection(item)
            for key, item in value.items()
            if not (key == "game_type" and item == REGULAR_SEASON_GAME_TYPE)
        }
    if isinstance(value, list):
        return [_legacy_regular_game_type_projection(item) for item in value]
    return value


def _resolve_run_target_date(
    *,
    requested_target_date: str | None,
    source_manifest: Mapping[str, Any],
    official_dates: Sequence[str],
    run_classification: str,
) -> str | None:
    unique_official_dates = sorted(set(official_dates))
    manifest_target = source_manifest.get("target_date")
    candidate = requested_target_date if requested_target_date is not None else manifest_target

    if candidate is not None:
        resolved = require_canonical_official_date(candidate, field_name="target_date")
        if unique_official_dates != [resolved]:
            raise ValueError(
                "P50C_TARGET_DATE_OFFICIAL_DATE_MISMATCH: target_date must equal every prediction official_date"
            )
        return resolved

    if len(unique_official_dates) == 1:
        return unique_official_dates[0]
    if run_classification == CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION:
        raise ValueError(
            "P50C_TARGET_DATE_REQUIRED: prospective daily runs must contain one canonical official_date"
        )
    return None


def create_p50c_prediction_run(
    repository_root: str | Path,
    *,
    pregame_input: NormalizedPregameInput | str | Path,
    run_classification: str = CLASSIFICATION_HISTORICAL_REHEARSAL,
    run_root: str | Path | None = None,
    created_at_utc: str = "2026-08-17T12:00:00Z",
    target_date: str | None = None,
    model_role: str = "CHAMPION",
) -> P50CCreateRunResult:
    """Create and freeze an immutable prediction run strictly before scheduled game start."""
    root = Path(repository_root).resolve()
    if model_role not in ("CHAMPION", "RESEARCH_CANDIDATE"):
        raise ValueError("P50C_UNSUPPORTED_MODEL_ROLE")
    if model_role == "RESEARCH_CANDIDATE" and (
        run_root is None or Path(run_root).resolve().is_relative_to(root)
    ):
        raise ValueError("P50C_RESEARCH_RUN_REQUIRES_ISOLATED_ROOT")
    bundle, legacy_missing_game_type = _load_p50c_pregame_input(pregame_input)


    validate_prediction_run_classification(
        run_classification,
        prediction_rows=bundle.prediction_rows,
        source_identity=bundle.source_identity,
        created_at_utc=created_at_utc,
    )

    game_types = {_prediction_game_type(row) for row in bundle.prediction_rows}
    if len(game_types) != 1:
        raise RuntimeError("P50C_MIXED_GAME_TYPE_RUN_REJECTED")
    resolved_game_type = next(iter(game_types))

    norm_fp = canonical_prediction_fingerprint(
        source_identity=bundle.source_identity,
        prediction_rows=bundle.prediction_rows,
        exclusion_rows=bundle.exclusion_rows,
        source_manifest=bundle.source_manifest,
    )

    target_universe = [
        {
            "game_pk": row.game_pk,
            "game_number": row.game_number,
            "provider_game_id": row.provider_game_id,
            "p37_prediction_row_id": row.p37_prediction_row_id,
        }
        for row in bundle.prediction_rows
    ]

    if run_root is not None:
        destination_root = Path(run_root).resolve()
    else:
        destination_root = (root / P50C_REPORT_RELATIVE_PATH / "runs").resolve()

    market_by_pred_id = {m.p37_prediction_row_id: m for m in bundle.market_rows}
    teams_by_pred_id = {
        row.p37_prediction_row_id: _prediction_team_identity(row, bundle, market_by_pred_id)
        for row in bundle.prediction_rows
    }
    source_dates = bundle.source_manifest.get("official_dates_by_prediction_row_id", {})
    missing_official_dates = [
        row
        for row in bundle.prediction_rows
        if row.p37_prediction_row_id not in market_by_pred_id
        and not (
            isinstance(source_dates, Mapping)
            and source_dates.get(row.p37_prediction_row_id) is not None
        )
    ]
    legacy_official_dates = (
        _legacy_official_dates_from_matching_run(
            destination_root,
            normalized_input_fingerprint=norm_fp,
            run_classification=run_classification,
            target_universe=target_universe,
        )
        if missing_official_dates
        else {}
    )
    official_dates_by_pred_id = {
        row.p37_prediction_row_id: _prediction_official_date(
            row, bundle, market_by_pred_id, legacy_official_dates
        )
        for row in bundle.prediction_rows
    }
    legacy_official_date_set = set(official_dates_by_pred_id.values())
    if legacy_official_dates and target_date is None and len(legacy_official_date_set) > 1:
        # The matched pre-contract run used a null manifest target_date for a
        # local slate whose authoritative provider official dates crossed UTC.
        resolved_target_date = None
    else:
        resolved_target_date = _resolve_run_target_date(
            requested_target_date=target_date,
            source_manifest=bundle.source_manifest,
            official_dates=tuple(official_dates_by_pred_id.values()),
            run_classification=run_classification,
        )

    pred_fps = [
        compute_prediction_row_fingerprint(
            row,
            model_role=model_role,
            official_date=official_dates_by_pred_id[row.p37_prediction_row_id],
            **teams_by_pred_id[row.p37_prediction_row_id],
        )
        for row in bundle.prediction_rows
    ]
    pred_bundle_fp = _sha256_projection(pred_fps)

    run_id = compute_deterministic_prediction_run_id(
        run_classification=run_classification,
        normalized_input_fingerprint=norm_fp,
        prediction_bundle_fingerprint=pred_bundle_fp,
        target_universe=target_universe,
    )

    run_dir = destination_root / run_id
    manifest_path = run_dir / "run_manifest.json"
    predictions_path = run_dir / "frozen_predictions.jsonl"
    exclusions_path = run_dir / "exclusions.jsonl"

    frozen_records = tuple(
        build_frozen_prediction_record(
            row,
            model_role=model_role,
            run_id=run_id,
            run_classification=run_classification,
            created_at_utc=created_at_utc,
            official_date=official_dates_by_pred_id[row.p37_prediction_row_id],
            **teams_by_pred_id[row.p37_prediction_row_id],
        )
        for row in bundle.prediction_rows
    )
    exclusion_records = tuple(dict(r) for r in bundle.exclusion_rows)


    manifest_payload = {
        "schema_version": P50C_RUN_MANIFEST_SCHEMA,
        "task_id": P50C_TASK_ID,
        "run_id": run_id,
        "run_classification": run_classification,
        "game_type": resolved_game_type,
        "lifecycle_state": STATE_FROZEN,
        "created_at_utc": created_at_utc,
        "target_date": resolved_target_date,
        "model_role": model_role,
        "target_universe_count": len(bundle.prediction_rows) + len(bundle.exclusion_rows),
        "eligible_prediction_count": len(frozen_records),
        "settled_total_count": 0,
        "pending_count": len(frozen_records),
        "exclusion_count": len(exclusion_records),
        "normalized_input_fingerprint": norm_fp,
        "prediction_bundle_fingerprint": pred_bundle_fp,
        "prediction_fingerprints": pred_fps,
        "claims": dict(P50C_CLAIMS),
    }
    if resolved_game_type != REGULAR_SEASON_GAME_TYPE:
        manifest_payload["model_domain_status"] = NON_R_MODEL_DOMAIN_STATUS

    # Idempotency and conflict check
    if manifest_path.is_file():
        existing_manifest = read_json_object(manifest_path)
        if (
            existing_manifest.get("run_id") == run_id
            and existing_manifest.get("prediction_bundle_fingerprint") == pred_bundle_fp
            and existing_manifest.get("normalized_input_fingerprint") == norm_fp
            and existing_manifest.get("run_classification") == run_classification
        ):
            if predictions_path.is_file():
                try:
                    existing_predictions = read_jsonl_objects(predictions_path)
                except (OSError, ValueError):
                    existing_predictions = []
                if _legacy_regular_game_type_projection(existing_predictions) == _legacy_regular_game_type_projection(
                    list(frozen_records)
                ):
                    if legacy_missing_game_type and "game_type" in existing_manifest:
                        raise RuntimeError(
                            "P50C_FRESH_GAME_TYPE_REQUIRED: missing game_type is compatible only with a matching pre-contract run"
                        )
                    return P50CCreateRunResult(
                        status="RECOGNIZED_IDENTICAL",
                        run_id=run_id,
                        run_dir=run_dir,
                        manifest=existing_manifest,
                        frozen_predictions=frozen_records,
                        exclusions=exclusion_records,
                    )
        raise RuntimeError(
            "P50C_RUN_AUTHORITY_CONFLICT: existing prediction run manifest conflicts with incoming authority"
        )

    if legacy_missing_game_type:
        raise RuntimeError(
            "P50C_FRESH_GAME_TYPE_REQUIRED: new prediction inputs must include the exact provider game_type"
        )

    for identity in teams_by_pred_id.values():
        require_prediction_team_identity(identity)

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(_json_bytes(manifest_payload))
    predictions_path.write_bytes(_jsonl_bytes(frozen_records))
    exclusions_path.write_bytes(_jsonl_bytes(exclusion_records))

    return P50CCreateRunResult(
        status="CREATED",
        run_id=run_id,
        run_dir=run_dir,
        manifest=manifest_payload,
        frozen_predictions=frozen_records,
        exclusions=exclusion_records,
    )


# --- Evaluation Arithmetic ---


def calculate_log_loss(probability: Decimal, target: int) -> Decimal:
    """Compute binary log loss with probability clipped to [1e-15, 1 - 1e-15]."""
    p_float = float(probability)
    p_clipped = max(min(p_float, 1.0 - 1e-15), 1e-15)
    if target == 1:
        loss = -math.log(p_clipped)
    else:
        loss = -math.log(1.0 - p_clipped)
    return Decimal(str(round(loss, 12)))


def compute_expected_calibration_error(
    predicted_probabilities: Sequence[Decimal],
    actual_outcomes: Sequence[int],
    num_bins: int = 10,
) -> Decimal:
    """Calculate Expected Calibration Error (ECE) with equal-width probability bins."""
    if len(predicted_probabilities) != len(actual_outcomes):
        raise ValueError("predicted_probabilities and actual_outcomes must have identical length")

    n = len(predicted_probabilities)
    if n == 0:
        return Decimal("0.000000")

    bin_counts = [0] * num_bins
    bin_correct = [0] * num_bins
    bin_prob_sums = [Decimal("0")] * num_bins

    for prob, outcome in zip(predicted_probabilities, actual_outcomes):
        bin_idx = min(int(prob * Decimal(num_bins)), num_bins - 1)
        bin_counts[bin_idx] += 1
        bin_correct[bin_idx] += outcome
        bin_prob_sums[bin_idx] += prob

    total_ece = Decimal("0")
    for i in range(num_bins):
        count = bin_counts[i]
        if count > 0:
            avg_acc = Decimal(bin_correct[i]) / Decimal(count)
            avg_conf = bin_prob_sums[i] / Decimal(count)
            bin_error = abs(avg_acc - avg_conf)
            weight = Decimal(count) / Decimal(n)
            total_ece += weight * bin_error

    return Decimal(str(round(float(total_ece), 8)))


def build_p50c_prediction_ledger_record(
    *,
    run_id: str,
    run_classification: str,
    frozen_prediction: Mapping[str, Any],
    result_record: NormalizedResultRecord,
    evaluated_at_utc: str,
) -> dict[str, Any]:
    """Construct one immutable prediction evaluation ledger record."""
    model_id_info = frozen_prediction["model_identity"]
    game_id_info = frozen_prediction["game_identity"]
    pred_auth = frozen_prediction["prediction_authority"]

    selection = model_id_info["selection"]
    actual_winner = result_record.actual_winner
    is_correct = selection == actual_winner
    correctness_target = 1 if is_correct else 0

    p_home = Decimal(str(model_id_info["p_home"]))
    p_away = Decimal(str(model_id_info["p_away"]))
    model_prob = p_home if selection == "HOME" else p_away
    game_type = effective_game_type(frozen_prediction)
    result_game_type = getattr(result_record, "game_type", None)
    result_game_type = REGULAR_SEASON_GAME_TYPE if result_game_type is None else result_game_type
    if result_game_type != game_type:
        raise ValueError("P50C_GAME_TYPE_MISMATCH: result and prediction game types differ")

    brier_component = (model_prob - Decimal(correctness_target)) ** 2
    log_loss_comp = calculate_log_loss(model_prob, correctness_target)

    feedback_identity = _sha256_projection(
        {
            "workflow_prediction_id": frozen_prediction["workflow_prediction_id"],
            "prediction_fingerprint": frozen_prediction["prediction_fingerprint"],
            "actual_winner": actual_winner,
            "is_correct": is_correct,
            "brier_component": str(brier_component),
            "log_loss_component": str(log_loss_comp),
        }
    )

    payload_without_id = {
        "schema_version": P50C_LEDGER_RECORD_SCHEMA,
        "run_id": run_id,
        "run_classification": run_classification,
        "prediction_identity": {
            "workflow_prediction_id": frozen_prediction["workflow_prediction_id"],
            "prediction_fingerprint": frozen_prediction["prediction_fingerprint"],
            "p37_prediction_row_id": pred_auth.get("p37_prediction_row_id"),
        },
        "game_identity": {
            "provider_namespace": game_id_info["provider_namespace"],
            "provider_game_id": game_id_info["provider_game_id"],
            "game_pk": game_id_info["game_pk"],
            "game_number": game_id_info["game_number"],
            "game_type": effective_game_type(frozen_prediction),
            "scheduled_start_utc": game_id_info["scheduled_start_utc"],
            "official_date": game_id_info["official_date"],
            "home_team": game_id_info["home_team"],
            "away_team": game_id_info["away_team"],
            "home_team_code": game_id_info["home_team_code"],
            "away_team_code": game_id_info["away_team_code"],
        },
        "model_identity": {
            "model_role": model_id_info["model_role"],
            "model_id": model_id_info["model_id"],
            "model_fingerprint": model_id_info["model_fingerprint"],
            "model_probability_source": model_id_info["model_probability_source"],
            "p_home": _decimal_text(p_home),
            "p_away": _decimal_text(p_away),
            "selection": selection,
            "model_probability": _decimal_text(model_prob),
        },
        "pregame_freeze_authority": {
            "created_at_utc": pred_auth.get("created_at_utc"),
            "prediction_fingerprint": frozen_prediction["prediction_fingerprint"],
        },
        "final_result_authority": {
            "status": result_record.status,
            "game_type": result_record.game_type,
            "home_score": result_record.home_score,
            "away_score": result_record.away_score,
            "actual_winner": result_record.actual_winner,
            "target_home_win": result_record.target_home_win,
            "result_observed_at_utc": result_record.result_observed_at_utc,
            "source_identity": result_record.source_identity,
        },
        "evaluation": {
            "selection": selection,
            "actual_winner": actual_winner,
            "is_correct": is_correct,
            "correctness_target": correctness_target,
            "brier_component": _decimal_text(brier_component),
            "log_loss_component": _decimal_text(log_loss_comp),
            "evaluated_at_utc": evaluated_at_utc,
        },
        "feedback": {
            "feedback_identity": feedback_identity,
        },
    }
    if model_id_info.get("model_domain_status") is not None:
        payload_without_id["model_identity"]["model_domain_status"] = model_id_info[
            "model_domain_status"
        ]
    if game_type != REGULAR_SEASON_GAME_TYPE:
        payload_without_id["game_identity"]["game_type"] = game_type
        payload_without_id["final_result_authority"]["game_type"] = game_type

    record_id = _sha256_projection(payload_without_id)
    return {
        "ledger_record_id": record_id,
        **payload_without_id,
    }


@dataclass(frozen=True, slots=True)
class P50CSettleRunResult:
    run_id: str
    run_classification: str
    lifecycle_state: str
    newly_settled_count: int
    total_settled_count: int
    pending_count: int
    settled_predictions: tuple[dict[str, Any], ...]
    summary: dict[str, Any]
    forward_summary: dict[str, Any]


def effective_market_id(record: Mapping[str, Any]) -> str:
    """Name a ledger row's market; only rows proven to be Moneyline are Moneyline.

    Rows written before ``market_id`` existed are Moneyline when they carry the
    Moneyline-only home/away win probabilities. A missing, conflicting or
    unrecognised market is reported under ``unknown`` or ``unknown:<id>``.
    """
    declared: set[str] = set()
    for source in (
        record,
        record.get("prediction_identity"),
        record.get("model_identity"),
        record.get("evaluation"),
    ):
        value = source.get("market_id") if isinstance(source, Mapping) else None
        if value is None:
            continue
        declared.add(value.strip().lower() if isinstance(value, str) else "")
    if not declared:
        model = record.get("model_identity")
        if isinstance(model, Mapping) and "p_home" in model and "p_away" in model:
            return MONEYLINE_MARKET_ID
        return UNKNOWN_MARKET_ID
    if len(declared) > 1 or declared == {""}:
        return UNKNOWN_MARKET_ID
    market_id = declared.pop()
    return market_id if market_id in MARKET_LABELS else f"{UNKNOWN_MARKET_ID}:{market_id}"


def wilson_interval_95(correct: int, count: int) -> tuple[Decimal, Decimal]:
    """Return the Wilson 95% interval for ``correct`` out of a positive ``count``."""
    accuracy = Decimal(correct) / Decimal(count)
    z = Decimal("1.959963984540054")
    n = Decimal(count)
    center = (accuracy + z*z/(2*n))/(1+z*z/n)
    half = z*(accuracy*(1-accuracy)/n + z*z/(4*n*n)).sqrt()/(1+z*z/n)
    return center - half, center + half


@dataclass(frozen=True, slots=True)
class MoneylineQuoteMatches:
    """Settled Moneyline predictions that have a comparable pregame quote.

    ``keys`` holds (run_id, prediction_fingerprint) pairs; ``None`` means the
    quotes could not be read, which is not the same as zero matches.
    """

    status: str
    keys: frozenset[tuple[str, str]] | None


QUOTES_NOT_EVALUATED = MoneylineQuoteMatches("NOT_EVALUATED", None)


def load_moneyline_quote_matches(ledger_root: str | Path) -> MoneylineQuoteMatches:
    """Match recorded pregame quotes to the settled Moneyline rows of one report tree.

    Reuses the read-only P50C market comparison and the policy already stored in
    the paper decision state. A broken quote source is reported as unknown so it
    can never block a settlement whose ledger rows are already appended.
    """
    from .p50c_market_comparison import MarketComparisonPolicy, evaluate_p50c_market_comparison

    resolved_ledger_root = Path(ledger_root).resolve()
    ledger_parts = (P50C_REPORT_RELATIVE_PATH / "ledger").parts
    if resolved_ledger_root.parts[-len(ledger_parts):] != ledger_parts:
        return MoneylineQuoteMatches("NO_QUOTE_SOURCE", frozenset())
    root = resolved_ledger_root.parents[len(ledger_parts) - 1]
    quote_root = root / PAPER_DECISION_REPORT_RELATIVE_PATH
    if not any(
        next(quote_root.rglob(name), None) for name in ("quote_snapshots.jsonl", "paper_state.json")
    ):
        return MoneylineQuoteMatches("NO_QUOTE_SOURCE", frozenset())
    try:
        parameters = read_json_object(quote_root / "paper_state.json")["policy_parameters"]
        report = evaluate_p50c_market_comparison(
            repository_root=root,
            quote_snapshots=quote_root,
            policy=MarketComparisonPolicy(
                min_net_ev=parameters["min_net_ev"],
                max_quote_age_seconds=parameters["max_quote_age_seconds"],
                paper_cost_per_unit=parameters["paper_cost_per_unit"],
            ),
        )
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return MoneylineQuoteMatches(f"QUOTE_COMPARISON_FAILED:{type(exc).__name__}", None)
    return MoneylineQuoteMatches(
        "COMPARED",
        frozenset(
            (row["run_id"], row["prediction_fingerprint"])
            for row in report["predictions"]
            if row["result_status"] == "FINAL" and row["market_status"] == "MATCHED"
        ),
    )


def _distinct_game_count(rows: Sequence[Mapping[str, Any]]) -> int:
    return len(
        {
            (
                row["game_identity"].get("provider_namespace"),
                row["game_identity"].get("provider_game_id"),
                row["game_identity"].get("game_number"),
            )
            for row in rows
        }
    )


def _conclusion(count: int | None, subject: str) -> dict[str, Any]:
    reached = count is not None and count >= MINIMUM_CONCLUSIVE_GAME_COUNT
    progress = f"{'UNKNOWN' if count is None else count}/{MINIMUM_CONCLUSIVE_GAME_COUNT}"
    return {
        "sample_sufficient": reached,
        "conclusion": (
            f"{subject} {progress}，已達最低場數，仍須依事前協議檢定"
            if reached
            else f"樣本不足（{subject} {progress}），不能下結論"
        ),
    }


def _forward_metrics_for_cohort(
    prospective_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    distinct_runs = sorted({row["run_id"] for row in prospective_rows})
    # A push has no winning side: it is settled but never graded.
    graded_rows = [
        row
        for row in prospective_rows
        if row["evaluation"].get("is_push") is not True
        and row["evaluation"]["is_correct"] is not None
    ]
    sample_count = len(graded_rows)
    correct_count = sum(1 for row in graded_rows if row["evaluation"]["is_correct"] is True)

    accuracy = wilson = mean_brier = mean_log_loss = ece = None
    if sample_count:
        accuracy = Decimal(correct_count) / Decimal(sample_count)
        wilson = [_decimal_text(bound) for bound in wilson_interval_95(correct_count, sample_count)]
        mean_brier = sum(
            Decimal(str(r["evaluation"]["brier_component"])) for r in graded_rows
        ) / Decimal(sample_count)
        mean_log_loss = sum(
            Decimal(str(r["evaluation"]["log_loss_component"])) for r in graded_rows
        ) / Decimal(sample_count)
        ece = compute_expected_calibration_error(
            [Decimal(str(r["model_identity"]["model_probability"])) for r in graded_rows],
            [int(r["evaluation"]["correctness_target"]) for r in graded_rows],
        )

    dates = [
        row["game_identity"]["official_date"]
        for row in prospective_rows
        if row.get("game_identity", {}).get("official_date")
    ]
    game_count = _distinct_game_count(graded_rows)

    return {
        "run_count": len(distinct_runs),
        "run_ids": distinct_runs,
        "frozen_prediction_count": len(prospective_rows),
        "settled_prediction_count": len(prospective_rows),
        "pending_count": 0,
        "push_count": len(prospective_rows) - sample_count,
        "sample_count": sample_count,
        "distinct_game_count": game_count,
        "correct_count": correct_count,
        "incorrect_count": sample_count - correct_count,
        "accuracy": _decimal_text(accuracy),
        "accuracy_wilson95": wilson,
        "brier_score": _decimal_text(mean_brier),
        "log_loss": _decimal_text(mean_log_loss),
        "expected_calibration_error": _decimal_text(ece),
        "first_target_date": min(dates) if dates else None,
        "last_target_date": max(dates) if dates else None,
        "PREDICTION_FORWARD_SAMPLE_COUNT": sample_count,
        **_conclusion(game_count, "已結算場數"),
    }


def compute_forward_prediction_summary(
    forward_records: Sequence[Mapping[str, Any]],
    *,
    quote_matches: MoneylineQuoteMatches = QUOTES_NOT_EVALUATED,
) -> dict[str, Any]:
    """Report cohorts by market and gameType; the headline is regular-season Moneyline."""
    prospective_rows = [
        row for row in forward_records
        if row.get("run_classification") == CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION
    ]
    grouped: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for row in prospective_rows:
        grouped.setdefault(effective_market_id(row), {}).setdefault(
            effective_game_type(row), []
        ).append(row)

    headline_rows = grouped.get(MONEYLINE_MARKET_ID, {}).get(REGULAR_SEASON_GAME_TYPE, [])
    if not headline_rows:
        priced_count: int | None = 0
    elif quote_matches.keys is None:
        priced_count = None
    else:
        priced_count = _distinct_game_count(
            [
                row
                for row in headline_rows
                if (row["run_id"], row["prediction_identity"]["prediction_fingerprint"])
                in quote_matches.keys
            ]
        )
    # The regular-season Moneyline threshold counts only games with a comparable quote.
    headline = {
        **_forward_metrics_for_cohort(headline_rows),
        **_conclusion(priced_count, "有賠率可比的例行賽"),
    }
    cohorts = {
        market_id: {
            game_type: {
                "market_id": market_id,
                "effective_game_type": game_type,
                **(
                    headline
                    if rows is headline_rows
                    else _forward_metrics_for_cohort(rows)
                ),
            }
            for game_type, rows in sorted(by_game_type.items())
        }
        for market_id, by_game_type in sorted(grouped.items())
    }
    return {
        **headline,
        "schema_version": P50C_FORWARD_SUMMARY_SCHEMA,
        "metric_market_id": MONEYLINE_MARKET_ID,
        "metric_game_type": REGULAR_SEASON_GAME_TYPE,
        "market_cohorts": cohorts,
        "all_market_record_count": len(prospective_rows),
        "priced_regular_season_moneyline": {
            "game_count": priced_count,
            "required_game_count": MINIMUM_CONCLUSIVE_GAME_COUNT,
            "progress": (
                f"{'UNKNOWN' if priced_count is None else priced_count}"
                f"/{MINIMUM_CONCLUSIVE_GAME_COUNT}"
            ),
            "quote_status": quote_matches.status,
        },
    }


def format_forward_summary_lines(summary: Mapping[str, Any]) -> list[str]:
    """Render the per-market forward results as short readable lines."""

    def percent(value: str) -> str:
        return f"{(Decimal(value) * 100).quantize(Decimal('0.01'), ROUND_HALF_UP)}%"

    def score(value: str) -> str:
        return str(Decimal(value).quantize(Decimal("0.0001"), ROUND_HALF_UP))

    def render(market_id: str, game_type: str, cohort: Mapping[str, Any]) -> str:
        market = MARKET_LABELS.get(market_id, f"未知盤口（{market_id}）")
        season = GAME_TYPE_LABELS.get(game_type, f"非例行賽（{game_type}）")
        name = f"{market}{season}"
        pushes = f"，走盤 {cohort['push_count']}" if cohort["push_count"] else ""
        if not cohort["sample_count"]:
            return f"{name}：0 場{pushes}；{cohort['conclusion']}"
        low, high = cohort["accuracy_wilson95"]
        return (
            f"{name}：{cohort['correct_count']}/{cohort['sample_count']}"
            f"（{percent(cohort['accuracy'])}），"
            f"Wilson 95% {percent(low)}–{percent(high)}，"
            f"Brier {score(cohort['brier_score'])}，log loss {score(cohort['log_loss'])}"
            f"{pushes}；{cohort['conclusion']}"
        )

    headline_key = (summary["metric_market_id"], summary["metric_game_type"])
    lines = [render(*headline_key, summary)]
    lines.extend(
        render(market_id, game_type, cohort)
        for market_id, by_game_type in summary["market_cohorts"].items()
        for game_type, cohort in by_game_type.items()
        if (market_id, game_type) != headline_key
    )
    priced = summary["priced_regular_season_moneyline"]
    quote_note = (
        "" if priced["quote_status"] == "COMPARED" else f"（賠率來源：{priced['quote_status']}）"
    )
    lines.append(f"有賽前賠率可比的獨贏例行賽：{priced['progress']}{quote_note}")
    lines.append(f"所有盤口筆數：{summary['all_market_record_count']}（只計筆數，不是命中率）")
    return lines


def apply_official_date_corrections(
    raw_records: Sequence[Mapping[str, Any]],
    correction_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Apply the P66A overlay to an immutable raw ledger projection."""
    effective_records = deepcopy([dict(row) for row in raw_records])
    raw_by_ledger_id: dict[str, dict[str, Any]] = {}
    effective_by_ledger_id: dict[str, dict[str, Any]] = {}

    for raw_row, effective_row in zip(raw_records, effective_records, strict=True):
        ledger_id = str(raw_row.get("ledger_record_id") or "").strip()
        if not ledger_id:
            raise ValueError("P66A_RAW_LEDGER_ID_REQUIRED: raw row is missing ledger_record_id")
        if ledger_id in raw_by_ledger_id:
            raise ValueError(f"P66A_DUPLICATE_RAW_LEDGER_ID: {ledger_id}")
        raw_by_ledger_id[ledger_id] = dict(raw_row)
        effective_by_ledger_id[ledger_id] = effective_row

    seen_corrections: set[str] = set()
    for correction in correction_records:
        if correction.get("schema_version") != P66A_OFFICIAL_DATE_CORRECTION_SCHEMA:
            raise ValueError("P66A_CORRECTION_SCHEMA_MISMATCH")
        ledger_id = str(correction.get("ledger_id") or "").strip()
        if not ledger_id:
            raise ValueError("P66A_CORRECTION_LEDGER_ID_REQUIRED")
        if ledger_id in seen_corrections:
            raise ValueError(f"P66A_DUPLICATE_CORRECTION_LEDGER_ID: {ledger_id}")
        seen_corrections.add(ledger_id)
        if ledger_id not in raw_by_ledger_id:
            raise ValueError(f"P66A_CORRECTION_UNKNOWN_LEDGER_ID: {ledger_id}")

        raw_row = raw_by_ledger_id[ledger_id]
        effective_row = effective_by_ledger_id[ledger_id]
        raw_game_identity = raw_row.get("game_identity", {})
        raw_prediction_identity = raw_row.get("prediction_identity", {})
        expected_game_pk = raw_game_identity.get("game_pk")
        if correction.get("official_game_pk") != expected_game_pk:
            raise ValueError(f"P66A_CORRECTION_GAME_PK_MISMATCH: {ledger_id}")
        if correction.get("run_id") != raw_row.get("run_id"):
            raise ValueError(f"P66A_CORRECTION_RUN_ID_MISMATCH: {ledger_id}")
        if correction.get("prediction_id") != raw_prediction_identity.get("workflow_prediction_id"):
            raise ValueError(f"P66A_CORRECTION_PREDICTION_ID_MISMATCH: {ledger_id}")

        original_date = require_canonical_official_date(
            correction.get("original_official_date"),
            field_name=f"correction {ledger_id} original_official_date",
        )
        corrected_date = require_canonical_official_date(
            correction.get("corrected_official_date"),
            field_name=f"correction {ledger_id} corrected_official_date",
        )
        if raw_game_identity.get("official_date") != original_date:
            raise ValueError(f"P66A_CORRECTION_ORIGINAL_DATE_MISMATCH: {ledger_id}")
        effective_row["game_identity"]["official_date"] = corrected_date

    return effective_records


def load_effective_forward_records(
    ledger_root: str | Path,
    *,
    correction_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load raw forensic authority and project its validated effective date view."""
    resolved_ledger_root = Path(ledger_root).resolve()
    raw_path = resolved_ledger_root / "prediction_forward_ledger.jsonl"
    raw_records = read_jsonl_objects(raw_path)
    resolved_correction_path = (
        Path(correction_path).resolve()
        if correction_path is not None
        else resolved_ledger_root.parent / "corrections" / P66A_OFFICIAL_DATE_CORRECTION_FILENAME
    )
    correction_records = read_jsonl_objects(resolved_correction_path)
    return apply_official_date_corrections(raw_records, correction_records)


def _forward_summary_from_ledger(ledger_root: Path) -> dict[str, Any]:
    return compute_forward_prediction_summary(
        load_effective_forward_records(ledger_root),
        quote_matches=load_moneyline_quote_matches(ledger_root),
    )


def write_p50c_forward_summary(ledger_root: str | Path) -> dict[str, Any]:
    """Regenerate the derived cumulative summary next to an existing ledger."""
    resolved_ledger_root = Path(ledger_root).resolve()
    summary = _forward_summary_from_ledger(resolved_ledger_root)
    (resolved_ledger_root / "forward_prediction_summary.json").write_bytes(_json_bytes(summary))
    return summary


def settle_p50c_prediction_run(
    repository_root: str | Path,
    *,
    run_dir: str | Path,
    result_input: Sequence[NormalizedResultRecord] | str | Path,
    ledger_root: str | Path | None = None,
    settled_at_utc: str = "2026-08-17T23:59:59Z",
) -> P50CSettleRunResult:
    """Evaluate and settle MLB FINAL results against an immutable frozen prediction run."""
    root = Path(repository_root).resolve()
    resolved_run_dir = Path(run_dir).resolve()
    manifest_path = resolved_run_dir / "run_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"prediction run manifest is missing: {manifest_path}")

    manifest = read_json_object(manifest_path)
    run_id = manifest["run_id"]
    run_classification = manifest["run_classification"]

    predictions_path = resolved_run_dir / "frozen_predictions.jsonl"
    frozen_predictions = read_jsonl_objects(predictions_path)
    if not frozen_predictions:
        raise RuntimeError("P50C_MISSING_FROZEN_PREDICTIONS: run contains no frozen predictions")

    if isinstance(result_input, (str, Path)):
        result_records = load_normalized_result_input(result_input)
    else:
        result_records = tuple(result_input)

    # Index results by prediction_row_id and (provider_namespace, provider_game_id, game_number)
    results_by_pred_id: dict[str, NormalizedResultRecord] = {}
    results_by_game_key: dict[tuple[str, str, int, str], NormalizedResultRecord] = {}

    for res in result_records:
        if not isinstance(res.game_type, str) or not res.game_type.strip():
            raise RuntimeError("P50C_RESULT_GAME_TYPE_REQUIRED: result needs exact provider game_type")
        if res.status != "FINAL":
            raise RuntimeError("P50C_NON_FINAL_RESULT_REJECTED: result status must be FINAL")
        if res.home_score == res.away_score:
            raise RuntimeError("P50C_TIE_RESULT_REJECTED: tie games not supported in MLB decision")

        if res.prediction_row_id:
            if res.prediction_row_id in results_by_pred_id:
                raise RuntimeError("P50C_CONFLICTING_RESULT_REJECTED: duplicate result for prediction")
            results_by_pred_id[res.prediction_row_id] = res

        game_key = (
            res.provider_namespace,
            res.provider_game_id,
            res.game_number,
            res.game_type,
        )
        if game_key in results_by_game_key:
            raise RuntimeError("P50C_CONFLICTING_RESULT_REJECTED: duplicate result for game identity")
        results_by_game_key[game_key] = res

    # Read existing settlements
    settlements_file = resolved_run_dir / "settled_predictions.jsonl"
    existing_settled_records = read_jsonl_objects(settlements_file)
    existing_settled_by_pred_fp = {
        row["prediction_identity"]["prediction_fingerprint"]: row
        for row in existing_settled_records
    }

    newly_settled: list[dict[str, Any]] = []
    all_settled: list[dict[str, Any]] = list(existing_settled_records)

    for frozen_pred in frozen_predictions:
        pred_fp = frozen_pred["prediction_fingerprint"]
        pred_auth_id = frozen_pred.get("prediction_authority", {}).get("p37_prediction_row_id", "")
        game_id = frozen_pred["game_identity"]
        game_key = (
            game_id["provider_namespace"],
            game_id["provider_game_id"],
            game_id["game_number"],
            effective_game_type(frozen_pred),
        )

        existing = existing_settled_by_pred_fp.get(pred_fp)

        # Match incoming result
        incoming_res = results_by_pred_id.get(pred_auth_id)
        if incoming_res is None:
            incoming_res = results_by_game_key.get(game_key)
        elif incoming_res.game_type != effective_game_type(frozen_pred):
            raise RuntimeError("P50C_GAME_TYPE_MISMATCH: result cohort disagrees with frozen prediction")

        if existing is not None:
            if incoming_res is not None:
                prev_winner = existing["final_result_authority"]["actual_winner"]
                prev_home = existing["final_result_authority"]["home_score"]
                prev_away = existing["final_result_authority"]["away_score"]
                if (
                    incoming_res.actual_winner != prev_winner
                    or incoming_res.home_score != prev_home
                    or incoming_res.away_score != prev_away
                ):
                    raise RuntimeError(
                        "P50C_CONFLICTING_RESULT_REJECTED: conflicting result authority for already-settled prediction"
                    )
            continue

        if incoming_res is not None:
            if (
                incoming_res.provider_game_id != game_id["provider_game_id"]
                or incoming_res.game_number != game_id["game_number"]
            ):
                raise RuntimeError("P50C_CONFLICTING_RESULT_REJECTED: outcome game identity mismatch")

            ledger_rec = build_p50c_prediction_ledger_record(
                run_id=run_id,
                run_classification=run_classification,
                frozen_prediction=frozen_pred,
                result_record=incoming_res,
                evaluated_at_utc=settled_at_utc,
            )
            newly_settled.append(ledger_rec)
            all_settled.append(ledger_rec)

    total_eligible = len(frozen_predictions)
    total_settled = len(all_settled)
    pending_count = total_eligible - total_settled

    if total_settled == 0:
        new_state = STATE_FROZEN
    elif total_settled < total_eligible:
        new_state = STATE_PARTIALLY_SETTLED
    else:
        new_state = STATE_SETTLED

    # Write settlements in run_dir
    settlements_file.write_bytes(_jsonl_bytes(all_settled))

    correct_count = sum(1 for r in all_settled if r["evaluation"]["is_correct"] is True)
    incorrect_count = total_settled - correct_count
    accuracy = Decimal(correct_count) / Decimal(total_settled) if total_settled > 0 else Decimal("0")

    brier_sum = sum(Decimal(str(r["evaluation"]["brier_component"])) for r in all_settled) if total_settled > 0 else Decimal("0")
    mean_brier = brier_sum / Decimal(total_settled) if total_settled > 0 else Decimal("0")

    log_loss_sum = sum(Decimal(str(r["evaluation"]["log_loss_component"])) for r in all_settled) if total_settled > 0 else Decimal("0")
    mean_log_loss = log_loss_sum / Decimal(total_settled) if total_settled > 0 else Decimal("0")

    probs = [Decimal(str(r["model_identity"]["model_probability"])) for r in all_settled]
    targets = [int(r["evaluation"]["correctness_target"]) for r in all_settled]
    ece = compute_expected_calibration_error(probs, targets)

    settlement_summary = {
        "schema_version": P50C_SETTLEMENT_SUMMARY_SCHEMA,
        "run_id": run_id,
        "run_classification": run_classification,
        "game_type": effective_game_type(frozen_predictions[0]),
        "lifecycle_state": new_state,
        "target_universe_count": manifest.get("target_universe_count", total_eligible),
        "eligible_prediction_count": total_eligible,
        "settled_total_count": total_settled,
        "pending_count": pending_count,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "accuracy": _decimal_text(accuracy) if total_settled > 0 else None,
        "brier_score": _decimal_text(mean_brier) if total_settled > 0 else None,
        "log_loss": _decimal_text(mean_log_loss) if total_settled > 0 else None,
        "expected_calibration_error": _decimal_text(ece) if total_settled > 0 else None,
        "feedback_row_count": total_settled,
    }
    (resolved_run_dir / "settlement_summary.json").write_bytes(_json_bytes(settlement_summary))

    updated_manifest = dict(manifest)
    updated_manifest["lifecycle_state"] = new_state
    updated_manifest["settled_total_count"] = total_settled
    updated_manifest["pending_count"] = pending_count
    manifest_path.write_bytes(_json_bytes(updated_manifest))

    # Update ledger
    if ledger_root is not None:
        resolved_ledger_root = Path(ledger_root).resolve()
    else:
        resolved_ledger_root = (root / P50C_REPORT_RELATIVE_PATH / "ledger").resolve()

    resolved_ledger_root.mkdir(parents=True, exist_ok=True)

    if run_classification == CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION:
        target_ledger_file = resolved_ledger_root / "prediction_forward_ledger.jsonl"
    else:
        target_ledger_file = resolved_ledger_root / "rehearsal_prediction_ledger.jsonl"

    existing_ledger_rows = read_jsonl_objects(target_ledger_file)
    existing_ledger_keys = {
        (row["run_id"], row["prediction_identity"]["prediction_fingerprint"]): row
        for row in existing_ledger_rows
    }

    rows_to_append: list[dict[str, Any]] = []
    for record in newly_settled:
        key = (record["run_id"], record["prediction_identity"]["prediction_fingerprint"])
        if key in existing_ledger_keys:
            existing_row = existing_ledger_keys[key]
            if existing_row != record:
                raise RuntimeError("P50C_CONFLICTING_RESULT_REJECTED: prediction ledger record conflict")
            continue
        rows_to_append.append(record)
        existing_ledger_keys[key] = record

    if rows_to_append:
        with target_ledger_file.open("ab") as f:
            f.write(_jsonl_bytes(rows_to_append))

    # Update forward cumulative summary
    forward_summary = write_p50c_forward_summary(resolved_ledger_root)

    return P50CSettleRunResult(
        run_id=run_id,
        run_classification=run_classification,
        lifecycle_state=new_state,
        newly_settled_count=len(newly_settled),
        total_settled_count=total_settled,
        pending_count=pending_count,
        settled_predictions=tuple(all_settled),
        summary=settlement_summary,
        forward_summary=forward_summary,
    )


def get_p50c_run_status(
    repository_root: str | Path,
    *,
    run_dir: str | Path,
) -> dict[str, Any]:
    """Return status and summary of an existing prediction run."""
    resolved_run_dir = Path(run_dir).resolve()
    manifest_path = resolved_run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prediction run manifest is missing: {manifest_path}")
    manifest = read_json_object(manifest_path)
    summary_path = resolved_run_dir / "settlement_summary.json"
    summary = read_json_object(summary_path) if summary_path.is_file() else {}
    return {
        "run_id": manifest["run_id"],
        "run_classification": manifest["run_classification"],
        "lifecycle_state": manifest["lifecycle_state"],
        "created_at_utc": manifest.get("created_at_utc"),
        "eligible_prediction_count": manifest["eligible_prediction_count"],
        "settled_total_count": manifest.get("settled_total_count", 0),
        "pending_count": manifest.get("pending_count", manifest["eligible_prediction_count"]),
        "exclusion_count": manifest.get("exclusion_count", 0),
        "settlement_summary": summary,
    }


def get_p50c_forward_summary(
    repository_root: str | Path,
    *,
    ledger_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return cumulative forward prediction summary."""
    root = Path(repository_root).resolve()
    if ledger_root is not None:
        resolved_ledger_root = Path(ledger_root).resolve()
    else:
        resolved_ledger_root = (root / P50C_REPORT_RELATIVE_PATH / "ledger").resolve()

    return _forward_summary_from_ledger(resolved_ledger_root)


__all__ = (
    "CLASSIFICATION_HISTORICAL_REHEARSAL",
    "CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION",
    "MINIMUM_CONCLUSIVE_GAME_COUNT",
    "MONEYLINE_MARKET_ID",
    "P50C_CLAIMS",
    "P50C_FORWARD_SUMMARY_SCHEMA",
    "P50C_LEDGER_RECORD_SCHEMA",
    "P50C_REPORT_RELATIVE_PATH",
    "P50C_RUN_MANIFEST_SCHEMA",
    "P50C_SETTLEMENT_SUMMARY_SCHEMA",
    "P50C_TASK_ID",
    "P66A_OFFICIAL_DATE_CORRECTION_FILENAME",
    "P66A_OFFICIAL_DATE_CORRECTION_SCHEMA",
    "NON_R_MODEL_DOMAIN_STATUS",
    "REGULAR_SEASON_GAME_TYPE",
    "STATE_FROZEN",
    "STATE_PARTIALLY_SETTLED",
    "STATE_SETTLED",
    "UNKNOWN_MARKET_ID",
    "VALID_CLASSIFICATIONS",
    "VALID_LIFECYCLE_STATES",
    "MoneylineQuoteMatches",
    "P50CCreateRunResult",
    "P50CSettleRunResult",
    "apply_official_date_corrections",
    "build_frozen_prediction_record",
    "build_p50c_prediction_ledger_record",
    "calculate_log_loss",
    "canonical_prediction_fingerprint",
    "compute_deterministic_prediction_run_id",
    "compute_expected_calibration_error",
    "compute_forward_prediction_summary",
    "compute_prediction_row_fingerprint",
    "create_p50c_prediction_run",
    "effective_game_type",
    "effective_market_id",
    "format_forward_summary_lines",
    "get_p50c_forward_summary",
    "get_p50c_run_status",
    "load_effective_forward_records",
    "load_moneyline_quote_matches",
    "require_canonical_official_date",
    "settle_p50c_prediction_run",
    "validate_prediction_run_classification",
    "wilson_interval_95",
    "write_p50c_forward_summary",
)
