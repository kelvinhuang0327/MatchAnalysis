"""Source-independent P43/P44 paper-workflow input boundary.

The workflow core consumes these normalized objects. It does not open
historical P37 prediction or P39 market artifact paths. Existing P40 row
types carry pregame semantics; the result record is the smallest extra
surface needed for scores, status, time, and source identity, then
projects onto P40AOutcomeRow without changing settlement math.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...baseball.domain.canonical_utc import parse_canonical_utc
from .p40a_moneyline_paper_bet_pass import (
    P40AAuthority,
    P40AMarketRow,
    P40AOutcomeRow,
    P40APredictionRow,
    _decimal,
    _positive_int,
    _sha,
    _text,
)


P44A_PREGAME_INPUT_SCHEMA = "p44a.normalized_pregame_input.v1"
P44A_RESULT_INPUT_SCHEMA = "p44a.normalized_result_input.v1"
# VOID authority/economics/identity/disclosure contracts
# (docs/void-settlement-design.md, steps 1-5) plus a prospective
# (shadow) evaluation contract: an explicit terminal non-played
# status, distinct from provider statuses such as
# Cancelled/Postponed/Suspended and from the FINAL result status.
# Parsing authority evidence or building the economics/identity/
# disclosure/prospective-evaluation contracts does not grade or
# settle anything; VOID settlement remains unsupported and every
# settlement path still fails closed.
P44A_VOID_AUTHORITY_INPUT_SCHEMA = "p44a.normalized_void_authority_input.v1"
P44A_VOID_GRADING_ECONOMICS_SCHEMA = "p44a.void_grading_economics_contract.v1"
P44A_VOID_IDENTITY_IDEMPOTENCY_SCHEMA = (
    "p44a.void_identity_idempotency_contract.v1"
)
P44A_VOID_DISCLOSURE_SCHEMA = "p44a.void_disclosure_contract.v1"
P44A_VOID_PROSPECTIVE_EVALUATION_SCHEMA = (
    "p44a.void_prospective_evaluation_contract.v1"
)
P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA = (
    "p44a.void_prospective_evaluation_summary_contract.v1"
)
P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA = (
    "p44a.void_prospective_scope_coverage_contract.v1"
)
P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA = (
    "p44a.void_prospective_evidence_manifest_contract.v1"
)
P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA = (
    "p44a.void_prospective_evidence_manifest_registry_contract.v1"
)
# Prospective evaluation is shadow-only evidence for a future owner
# decision: it reports what VOID grading would do if activated, while
# applying no settlement and leaving the position pending.
VOID_PROSPECTIVE_EVALUATION_MODE = "PROSPECTIVE_SHADOW_ONLY_NOT_SETTLED"
VOID_PROSPECTIVE_OUTCOME = "WOULD_BE_VOID_IF_ACTIVATED"
TERMINAL_NON_PLAYED_STATUS = "TERMINAL_NON_PLAYED"
VOID_TERMINAL_REASONS = frozenset({"CANCELLED_NO_RESCHEDULE"})
VOID_REPLAY_POLICY = "IDEMPOTENT_REPLAY_NO_OP"
VOID_CONFLICT_POLICY = "REJECT_CONFLICT_FAIL_CLOSED"
# Single source for the disclosed VOID support state (design step 5):
# metrics and disclosure text must use this exact value until VOID
# grading actually ships, and then change together, never silently.
VOID_SUPPORT_NOT_SUPPORTED = "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT"
VOID_DISCLOSURE_CHANGE_POLICY = (
    "CHANGE_ONLY_WITH_VOID_GRADING_DECISION_RECORD_AND_CHARACTERIZATION_TESTS"
)
P44A_REPORT_RELATIVE_PATH = Path("report/p44a_source_agnostic_prospective_input")

FORBIDDEN_PREGAME_FIELD_NAMES = frozenset(
    {
        "actual_winner",
        "target_home_win",
        "final_score",
        "final_winner",
        "final_game_outcome",
        "home_score",
        "away_score",
        "boxscore",
        "settlement",
        "settlement_status",
        "evaluation",
        "feedback",
        "incumbent_correct",
        "challenger_correct",
        "incumbent_brier_contribution",
        "challenger_brier_contribution",
        "incumbent_log_loss_contribution",
        "challenger_log_loss_contribution",
        "champion_log_loss_contribution",
        "paired_brier_delta",
        "net_paper_units",
        "descriptive_roi",
    }
)

_PREDICTION_REQUIRED = (
    "p37_fold_id",
    "p37_window",
    "p37_prediction_row_id",
    "provider_namespace",
    "provider_game_id",
    "game_pk",
    "game_number",
    "scheduled_start_utc",
    "champion_model_id",
    "champion_model_fingerprint",
    "champion_home_probability",
    "challenger_model_id",
    "challenger_model_fingerprint",
    "challenger_home_probability",
    "game_type",
)
_MARKET_REQUIRED = (
    "p37_fold_id",
    "p37_window",
    "p37_prediction_row_id",
    "provider_namespace",
    "provider_game_id",
    "game_pk",
    "game_number",
    "official_date",
    "scheduled_start_utc",
    "home_team",
    "away_team",
    "home_team_code",
    "away_team_code",
    "market_snapshot_id",
    "market_observed_at_utc",
    "local_fetched_at_utc",
    "source_match_id",
    "home_decimal_odds",
    "away_decimal_odds",
)
_RESULT_REQUIRED = (
    "prediction_row_id",
    "provider_namespace",
    "provider_game_id",
    "game_number",
    "status",
    "home_score",
    "away_score",
    "result_observed_at_utc",
    "source_identity",
    "game_type",
)
_VOID_AUTHORITY_REQUIRED = (
    "prediction_row_id",
    "provider_namespace",
    "provider_game_id",
    "game_number",
    "status",
    "terminal_reason",
    "will_not_be_played_or_completed",
    "authority_observed_at_utc",
    "source_identity",
    "game_type",
)
# A terminal non-played game has no score or winner; carrying either would
# overload the result contract instead of stating the terminal fact.
_VOID_AUTHORITY_FORBIDDEN = frozenset(
    {"home_score", "away_score", "actual_winner", "final_winner", "target_home_win"}
)


def _duplicate_rejecting_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_duplicate_rejecting_pairs,
    )
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path} contains a blank row at line {line_number}")
        value = json.loads(line, object_pairs_hook=_duplicate_rejecting_pairs)
        if not isinstance(value, dict):
            raise ValueError(f"{path} row {line_number} must be an object")
        rows.append(value)
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows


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


def collect_forbidden_pregame_fields(value: Any) -> list[str]:
    """Return outcome/settlement/evaluation keys found anywhere in a payload."""

    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in FORBIDDEN_PREGAME_FIELD_NAMES:
                found.append(str(key))
            found.extend(collect_forbidden_pregame_fields(item))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            found.extend(collect_forbidden_pregame_fields(item))
    return found


def reject_pregame_outcome_fields(value: Any) -> None:
    forbidden = collect_forbidden_pregame_fields(value)
    if forbidden:
        unique = ", ".join(sorted(set(forbidden)))
        raise ValueError(
            "P44A_PREGAME_OUTCOME_FIELDS_REJECTED "
            f"normalized pregame input must not contain {unique}"
        )


def _require_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    return value


def _require_object_list(value: Any, *, field_name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field_name} must be a non-empty JSON array")
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"{field_name}[{index}] must be a JSON object")
        rows.append(item)
    return rows


def _reject_conflicting_game_type_alias(row: Mapping[str, Any], *, field_name: str) -> None:
    if (
        "game_type" in row
        and "gameType" in row
        and row["game_type"] != row["gameType"]
    ):
        raise ValueError(f"{field_name} game_type and gameType disagree")


def _parse_prediction_row(row: Mapping[str, Any]) -> P40APredictionRow:
    _reject_conflicting_game_type_alias(row, field_name="normalized pregame prediction")
    missing = [key for key in _PREDICTION_REQUIRED if key not in row]
    if missing:
        raise ValueError(f"normalized pregame prediction missing keys: {missing}")
    probability = _decimal(
        row.get("champion_home_probability"), field_name="champion_home_probability"
    )
    if not Decimal("0") < probability < Decimal("1"):
        raise ValueError("champion_home_probability is outside the probability domain")
    challenger_probability = _decimal(
        row.get("challenger_home_probability"), field_name="challenger_home_probability"
    )
    if not Decimal("0") < challenger_probability < Decimal("1"):
        raise ValueError("challenger_home_probability is outside the probability domain")
    scheduled_start_utc = _text(
        row.get("scheduled_start_utc"), field_name="scheduled_start_utc"
    )
    parse_canonical_utc(scheduled_start_utc)
    game_type = row.get("game_type")
    if not isinstance(game_type, str) or not game_type.strip():
        raise ValueError("normalized pregame game_type must be a non-empty provider value")
    return P40APredictionRow(
        p37_fold_id=_text(row.get("p37_fold_id"), field_name="p37_fold_id"),
        p37_window=_text(row.get("p37_window"), field_name="p37_window"),
        p37_prediction_row_id=_sha(
            row.get("p37_prediction_row_id"), field_name="p37_prediction_row_id"
        ),
        provider_namespace=_text(
            row.get("provider_namespace"), field_name="provider_namespace"
        ),
        provider_game_id=_text(
            row.get("provider_game_id"), field_name="provider_game_id"
        ),
        game_pk=_positive_int(row.get("game_pk"), field_name="game_pk"),
        game_number=_positive_int(row.get("game_number"), field_name="game_number"),
        scheduled_start_utc=scheduled_start_utc,
        champion_model_id=_text(
            row.get("champion_model_id"), field_name="champion_model_id"
        ),
        champion_model_fingerprint=_sha(
            row.get("champion_model_fingerprint"),
            field_name="champion_model_fingerprint",
        ),
        champion_home_probability=probability,
        challenger_model_id=_text(
            row.get("challenger_model_id"), field_name="challenger_model_id"
        ),
        challenger_model_fingerprint=_sha(
            row.get("challenger_model_fingerprint"),
            field_name="challenger_model_fingerprint",
        ),
        challenger_home_probability=challenger_probability,
        game_type=game_type,
    )


def _assert_strictly_pregame(*, observed_at: str, fetched_at: str, scheduled_start: str) -> None:
    parse_canonical_utc(observed_at)
    parse_canonical_utc(fetched_at)
    parse_canonical_utc(scheduled_start)
    if observed_at >= scheduled_start:
        raise ValueError("P43A market observation is not strictly pregame")
    if fetched_at >= scheduled_start:
        raise ValueError("P43A local fetch is not strictly pregame")


def _parse_market_row(row: Mapping[str, Any]) -> P40AMarketRow:
    missing = [key for key in _MARKET_REQUIRED if key not in row]
    if missing:
        raise ValueError(f"normalized pregame market missing keys: {missing}")
    scheduled_start_utc = _text(
        row.get("scheduled_start_utc"), field_name="scheduled_start_utc"
    )
    market_observed_at_utc = _text(
        row.get("market_observed_at_utc"), field_name="market_observed_at_utc"
    )
    local_fetched_at_utc = _text(
        row.get("local_fetched_at_utc"), field_name="local_fetched_at_utc"
    )
    _assert_strictly_pregame(
        observed_at=market_observed_at_utc,
        fetched_at=local_fetched_at_utc,
        scheduled_start=scheduled_start_utc,
    )
    home_odds = _decimal(row.get("home_decimal_odds"), field_name="home_decimal_odds")
    away_odds = _decimal(row.get("away_decimal_odds"), field_name="away_decimal_odds")
    if home_odds <= Decimal("1") or away_odds <= Decimal("1"):
        raise ValueError("normalized pregame market contains a malformed decimal price")
    return P40AMarketRow(
        p37_fold_id=_text(row.get("p37_fold_id"), field_name="p37_fold_id"),
        p37_window=_text(row.get("p37_window"), field_name="p37_window"),
        p37_prediction_row_id=_sha(
            row.get("p37_prediction_row_id"), field_name="p37_prediction_row_id"
        ),
        provider_namespace=_text(
            row.get("provider_namespace"), field_name="provider_namespace"
        ),
        provider_game_id=_text(
            row.get("provider_game_id"), field_name="provider_game_id"
        ),
        game_pk=_positive_int(row.get("game_pk"), field_name="game_pk"),
        game_number=_positive_int(row.get("game_number"), field_name="game_number"),
        official_date=_text(row.get("official_date"), field_name="official_date"),
        scheduled_start_utc=scheduled_start_utc,
        home_team=_text(row.get("home_team"), field_name="home_team"),
        away_team=_text(row.get("away_team"), field_name="away_team"),
        home_team_code=_text(row.get("home_team_code"), field_name="home_team_code"),
        away_team_code=_text(row.get("away_team_code"), field_name="away_team_code"),
        market_snapshot_id=_sha(
            row.get("market_snapshot_id"), field_name="market_snapshot_id"
        ),
        market_observed_at_utc=market_observed_at_utc,
        local_fetched_at_utc=local_fetched_at_utc,
        source_match_id=_text(row.get("source_match_id"), field_name="source_match_id"),
        home_decimal_odds=home_odds,
        away_decimal_odds=away_odds,
    )


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


@dataclass(frozen=True, slots=True)
class NormalizedPregameInput:
    """Source-independent pregame prediction + market bundle."""

    source_identity: str
    prediction_rows: tuple[P40APredictionRow, ...]
    market_rows: tuple[P40AMarketRow, ...]
    exclusion_rows: tuple[dict[str, Any], ...]
    source_manifest: dict[str, Any]
    authority_hashes: dict[str, str]
    p37_summary: dict[str, Any]
    p39_summary: dict[str, Any]
    p39_source_manifest: dict[str, Any]

    def to_authority(self, repository_root: str | Path) -> P40AAuthority:
        if self.outcome_payload_present():
            raise RuntimeError("P43A pregame freeze received a postgame payload")
        return P40AAuthority(
            repository_root=Path(repository_root).resolve(),
            p39_summary=dict(self.p39_summary),
            p39_source_manifest=dict(self.p39_source_manifest),
            p37_summary=dict(self.p37_summary),
            market_rows=self.market_rows,
            prediction_rows=self.prediction_rows,
            outcome_rows=(),
            source_manifest=dict(self.source_manifest),
        )

    def outcome_payload_present(self) -> bool:
        return False

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_PREGAME_INPUT_SCHEMA,
            "source_identity": self.source_identity,
            "predictions": [prediction_row_to_payload(row) for row in self.prediction_rows],
            "markets": [market_row_to_payload(row) for row in self.market_rows],
            "exclusions": [dict(row) for row in self.exclusion_rows],
            "source_manifest": dict(self.source_manifest),
            "authority_hashes": dict(self.authority_hashes),
        }


def prediction_row_to_payload(row: P40APredictionRow) -> dict[str, Any]:
    return {
        "p37_fold_id": row.p37_fold_id,
        "p37_window": row.p37_window,
        "p37_prediction_row_id": row.p37_prediction_row_id,
        "provider_namespace": row.provider_namespace,
        "provider_game_id": row.provider_game_id,
        "game_pk": row.game_pk,
        "game_number": row.game_number,
        "scheduled_start_utc": row.scheduled_start_utc,
        "champion_model_id": row.champion_model_id,
        "champion_model_fingerprint": row.champion_model_fingerprint,
        "champion_home_probability": _decimal_text(row.champion_home_probability),
        "challenger_model_id": row.challenger_model_id,
        "challenger_model_fingerprint": row.challenger_model_fingerprint,
        "challenger_home_probability": _decimal_text(row.challenger_home_probability),
        "game_type": row.game_type,
    }


def market_row_to_payload(row: P40AMarketRow) -> dict[str, Any]:
    return {
        "p37_fold_id": row.p37_fold_id,
        "p37_window": row.p37_window,
        "p37_prediction_row_id": row.p37_prediction_row_id,
        "provider_namespace": row.provider_namespace,
        "provider_game_id": row.provider_game_id,
        "game_pk": row.game_pk,
        "game_number": row.game_number,
        "official_date": row.official_date,
        "scheduled_start_utc": row.scheduled_start_utc,
        "home_team": row.home_team,
        "away_team": row.away_team,
        "home_team_code": row.home_team_code,
        "away_team_code": row.away_team_code,
        "market_snapshot_id": row.market_snapshot_id,
        "market_observed_at_utc": row.market_observed_at_utc,
        "local_fetched_at_utc": row.local_fetched_at_utc,
        "source_match_id": row.source_match_id,
        "home_decimal_odds": _decimal_text(row.home_decimal_odds),
        "away_decimal_odds": _decimal_text(row.away_decimal_odds),
    }


def parse_normalized_pregame_payload(payload: Mapping[str, Any]) -> NormalizedPregameInput:
    reject_pregame_outcome_fields(payload.get("predictions"))
    reject_pregame_outcome_fields(payload.get("markets"))
    reject_pregame_outcome_fields(payload.get("exclusions"))
    top_level_forbidden = sorted(
        set(payload).intersection(FORBIDDEN_PREGAME_FIELD_NAMES)
    )
    if top_level_forbidden:
        raise ValueError(
            "P44A_PREGAME_OUTCOME_FIELDS_REJECTED "
            f"normalized pregame input must not contain {', '.join(top_level_forbidden)}"
        )
    schema = payload.get("schema_version")
    if schema != P44A_PREGAME_INPUT_SCHEMA:
        raise ValueError(
            f"normalized pregame schema must be {P44A_PREGAME_INPUT_SCHEMA}, got {schema!r}"
        )
    source_identity = _text(payload.get("source_identity"), field_name="source_identity")
    if source_identity.lower() == "live":
        raise ValueError("normalized pregame input must not be labeled live")
    predictions = tuple(
        _parse_prediction_row(row)
        for row in _require_object_list(payload.get("predictions"), field_name="predictions")
    )
    markets = tuple(
        _parse_market_row(row)
        for row in _require_object_list(payload.get("markets"), field_name="markets")
    )
    raw_exclusions = payload.get("exclusions", [])
    if raw_exclusions is None:
        raw_exclusions = []
    if not isinstance(raw_exclusions, list):
        raise ValueError("exclusions must be a JSON array")
    exclusions: list[dict[str, Any]] = []
    for index, item in enumerate(raw_exclusions):
        if not isinstance(item, dict):
            raise ValueError(f"exclusions[{index}] must be a JSON object")
        reject_pregame_outcome_fields(item)
        exclusions.append(dict(item))
    source_manifest = _require_mapping(
        payload.get("source_manifest"), field_name="source_manifest"
    )
    p37a = source_manifest.get("p37a")
    p39a = source_manifest.get("p39a")
    if not isinstance(p37a, Mapping) or not isinstance(p39a, Mapping):
        raise ValueError("source_manifest must carry opaque p37a/p39a identity hashes")
    _sha(p37a.get("p37_comparisons_sha256"), field_name="p37_comparisons_sha256")
    _sha(p39a.get("legacy_source_sha256"), field_name="legacy_source_sha256")
    authority_hashes = payload.get("authority_hashes", {})
    if authority_hashes is None:
        authority_hashes = {}
    if not isinstance(authority_hashes, dict):
        raise ValueError("authority_hashes must be a JSON object")
    prediction_by_id = {row.p37_prediction_row_id: row for row in predictions}
    seen_markets: set[str] = set()
    for market in markets:
        if market.p37_prediction_row_id in seen_markets:
            raise ValueError("normalized pregame market identities are not unique")
        seen_markets.add(market.p37_prediction_row_id)
        prediction = prediction_by_id.get(market.p37_prediction_row_id)
        if prediction is None:
            raise ValueError(
                "normalized market row has no prediction authority: "
                f"{market.p37_prediction_row_id}"
            )
        for field_name in (
            "p37_fold_id",
            "p37_window",
            "provider_namespace",
            "provider_game_id",
            "game_pk",
            "game_number",
            "scheduled_start_utc",
        ):
            if getattr(market, field_name) != getattr(prediction, field_name):
                raise ValueError(f"normalized prediction/market identity mismatch in {field_name}")
    return NormalizedPregameInput(
        source_identity=source_identity,
        prediction_rows=predictions,
        market_rows=markets,
        exclusion_rows=tuple(exclusions),
        source_manifest=dict(source_manifest),
        authority_hashes={
            _text(key, field_name="authority_hash_key"): _text(
                value, field_name="authority_hash_value"
            )
            for key, value in authority_hashes.items()
        },
        p37_summary={},
        p39_summary={},
        p39_source_manifest={},
    )


def resolve_normalized_pregame_path(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.is_dir():
        candidate = resolved / "pregame_input.json"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"normalized pregame directory has no pregame_input.json: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"normalized pregame input is missing: {resolved}")
    return resolved


def load_normalized_pregame_input(path: str | Path) -> NormalizedPregameInput:
    """Load a source-independent pregame bundle from JSON."""

    payload = _read_json_object(resolve_normalized_pregame_path(path))
    return parse_normalized_pregame_payload(payload)


def write_normalized_pregame_input(
    path: str | Path,
    pregame: NormalizedPregameInput,
) -> Path:
    destination = Path(path)
    if destination.suffix.lower() != ".json":
        destination = destination / "pregame_input.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_bytes() != _json_bytes(pregame.to_payload()):
        raise RuntimeError(
            "P43A_CONFLICTING_EXISTING_ARTIFACT "
            f"{destination.name} already exists with a different payload"
        )
    if not destination.exists():
        destination.write_bytes(_json_bytes(pregame.to_payload()))
    return destination


@dataclass(frozen=True, slots=True)
class NormalizedResultRecord:
    """Independent final-result observation used only after freeze."""

    prediction_row_id: str
    provider_namespace: str
    provider_game_id: str
    game_number: int
    status: str
    home_score: int
    away_score: int
    result_observed_at_utc: str
    source_identity: str
    game_type: str | None = None

    @property
    def actual_winner(self) -> str:
        if self.home_score > self.away_score:
            return "HOME"
        return "AWAY"

    @property
    def target_home_win(self) -> int:
        return 1 if self.actual_winner == "HOME" else 0

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": P44A_RESULT_INPUT_SCHEMA,
            "prediction_row_id": self.prediction_row_id,
            "provider_namespace": self.provider_namespace,
            "provider_game_id": self.provider_game_id,
            "game_number": self.game_number,
            "status": self.status,
            "home_score": self.home_score,
            "away_score": self.away_score,
            "result_observed_at_utc": self.result_observed_at_utc,
            "source_identity": self.source_identity,
            "game_type": self.game_type,
        }
        return payload

    def to_p40_outcome(self) -> P40AOutcomeRow:
        return P40AOutcomeRow(
            p37_prediction_row_id=self.prediction_row_id,
            provider_game_id=self.provider_game_id,
            actual_winner=self.actual_winner,
            target_home_win=self.target_home_win,
        )


def _require_score(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer >= 0")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0")
    return value


def parse_normalized_result_payload(row: Mapping[str, Any]) -> NormalizedResultRecord:
    _reject_conflicting_game_type_alias(row, field_name="normalized result row")
    missing = [key for key in _RESULT_REQUIRED if key not in row]
    if missing:
        raise ValueError(f"normalized result row missing keys: {missing}")
    schema = row.get("schema_version")
    if schema not in (None, P44A_RESULT_INPUT_SCHEMA):
        raise ValueError(
            f"normalized result schema must be {P44A_RESULT_INPUT_SCHEMA}, got {schema!r}"
        )
    status = _text(row.get("status"), field_name="status")
    if status != "FINAL":
        raise RuntimeError("P43A_NON_FINAL_RESULT_FAIL_CLOSED")
    home_score = _require_score(row.get("home_score"), field_name="home_score")
    away_score = _require_score(row.get("away_score"), field_name="away_score")
    if home_score == away_score:
        raise RuntimeError("P43A_NON_FINAL_RESULT_FAIL_CLOSED")
    observed_at = _text(
        row.get("result_observed_at_utc"), field_name="result_observed_at_utc"
    )
    parse_canonical_utc(observed_at)
    game_type = row.get("game_type", row.get("gameType"))
    if "game_type" in row and "gameType" in row and row["game_type"] != row["gameType"]:
        raise ValueError("normalized result game_type and gameType disagree")
    if not isinstance(game_type, str) or not game_type.strip():
        raise ValueError("normalized result game_type must be a non-empty provider value")
    return NormalizedResultRecord(
        prediction_row_id=_sha(row.get("prediction_row_id"), field_name="prediction_row_id"),
        provider_namespace=_text(
            row.get("provider_namespace"), field_name="provider_namespace"
        ),
        provider_game_id=_text(
            row.get("provider_game_id"), field_name="provider_game_id"
        ),
        game_number=_positive_int(row.get("game_number"), field_name="game_number"),
        status=status,
        home_score=home_score,
        away_score=away_score,
        result_observed_at_utc=observed_at,
        source_identity=_text(row.get("source_identity"), field_name="source_identity"),
        game_type=game_type,
    )


@dataclass(frozen=True, slots=True)
class NormalizedVoidAuthorityRecord:
    """Authoritative terminal non-played evidence (contract only).

    This record states that a game will not be played/completed. It is
    deliberately not a result: it carries no score or winner, has no
    projection onto an outcome row, and no settlement path consumes it
    yet, so positions on such games remain pending (fail-closed).
    """

    prediction_row_id: str
    provider_namespace: str
    provider_game_id: str
    game_number: int
    status: str
    terminal_reason: str
    will_not_be_played_or_completed: bool
    authority_observed_at_utc: str
    source_identity: str
    game_type: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_AUTHORITY_INPUT_SCHEMA,
            "prediction_row_id": self.prediction_row_id,
            "provider_namespace": self.provider_namespace,
            "provider_game_id": self.provider_game_id,
            "game_number": self.game_number,
            "status": self.status,
            "terminal_reason": self.terminal_reason,
            "will_not_be_played_or_completed": self.will_not_be_played_or_completed,
            "authority_observed_at_utc": self.authority_observed_at_utc,
            "source_identity": self.source_identity,
            "game_type": self.game_type,
        }


def parse_normalized_void_authority_payload(
    row: Mapping[str, Any],
) -> NormalizedVoidAuthorityRecord:
    """Parse explicit VOID authority evidence, failing closed otherwise.

    Only an authoritative record that explicitly attests the game will
    not be played/completed, with a supported terminal reason, parses.
    Provider statuses (Cancelled/Postponed/Suspended/VOID), a FINAL
    result, a missing/false attestation, or score/winner fields are all
    rejected; absence of a FINAL result is never sufficient evidence.
    """
    _reject_conflicting_game_type_alias(row, field_name="normalized void authority row")
    forbidden = sorted(set(row).intersection(_VOID_AUTHORITY_FORBIDDEN))
    if forbidden:
        raise ValueError(
            "VOID_AUTHORITY_SCORE_FIELDS_REJECTED "
            f"void authority input must not contain {', '.join(forbidden)}"
        )
    missing = [key for key in _VOID_AUTHORITY_REQUIRED if key not in row]
    if missing:
        raise ValueError(f"normalized void authority row missing keys: {missing}")
    schema = row.get("schema_version")
    if schema != P44A_VOID_AUTHORITY_INPUT_SCHEMA:
        raise ValueError(
            "normalized void authority schema must be "
            f"{P44A_VOID_AUTHORITY_INPUT_SCHEMA}, got {schema!r}"
        )
    status = _text(row.get("status"), field_name="status")
    if status != TERMINAL_NON_PLAYED_STATUS:
        raise RuntimeError("VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED")
    if row.get("will_not_be_played_or_completed") is not True:
        raise RuntimeError("VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED")
    terminal_reason = _text(row.get("terminal_reason"), field_name="terminal_reason")
    if terminal_reason not in VOID_TERMINAL_REASONS:
        raise RuntimeError("VOID_AUTHORITY_REASON_NOT_SUPPORTED_FAIL_CLOSED")
    observed_at = _text(
        row.get("authority_observed_at_utc"), field_name="authority_observed_at_utc"
    )
    parse_canonical_utc(observed_at)
    game_type = row.get("game_type", row.get("gameType"))
    if not isinstance(game_type, str) or not game_type.strip():
        raise ValueError(
            "normalized void authority game_type must be a non-empty provider value"
        )
    return NormalizedVoidAuthorityRecord(
        prediction_row_id=_sha(row.get("prediction_row_id"), field_name="prediction_row_id"),
        provider_namespace=_text(
            row.get("provider_namespace"), field_name="provider_namespace"
        ),
        provider_game_id=_text(
            row.get("provider_game_id"), field_name="provider_game_id"
        ),
        game_number=_positive_int(row.get("game_number"), field_name="game_number"),
        status=status,
        terminal_reason=terminal_reason,
        will_not_be_played_or_completed=True,
        authority_observed_at_utc=observed_at,
        source_identity=_text(row.get("source_identity"), field_name="source_identity"),
        game_type=game_type,
    )


def _void_decimal_text(value: Decimal) -> str:
    normalized = format(value.normalize(), "f")
    return "0" if normalized in ("-0", "") else normalized


@dataclass(frozen=True, slots=True)
class VoidGradingEconomicsContract:
    """VOID grading economics (contract only, design step 3).

    Pins what a future VOID grade must do economically: the paper stake
    is returned in full, net paper units and paper cost are zero, the
    position counts toward the ``void`` metric, and it is excluded from
    both the settled non-void denominator and the ROI denominator. No
    settlement path consumes this contract yet, so building one settles
    nothing and positions on terminal non-played games remain pending.
    Inconsistent economics fail closed at construction.
    """

    prediction_row_id: str
    provider_namespace: str
    provider_game_id: str
    game_number: int
    stake_units: Decimal
    returned_stake_units: Decimal
    net_paper_units: Decimal
    paper_cost_units: Decimal
    counts_toward_void_metric: bool
    included_in_settled_non_void_denominator: bool
    included_in_roi_denominator: bool

    def __post_init__(self) -> None:
        for field_name in (
            "stake_units",
            "returned_stake_units",
            "net_paper_units",
            "paper_cost_units",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be a finite decimal")
            object.__setattr__(
                self, field_name, _decimal(value, field_name=field_name)
            )
        if self.stake_units <= 0:
            raise ValueError(
                "VOID_ECONOMICS_STAKE_NOT_POSITIVE_FAIL_CLOSED "
                "stake_units must be positive"
            )
        if self.returned_stake_units != self.stake_units:
            raise ValueError(
                "VOID_ECONOMICS_STAKE_NOT_RETURNED_FAIL_CLOSED "
                "returned_stake_units must equal stake_units"
            )
        if self.net_paper_units != 0 or self.paper_cost_units != 0:
            raise ValueError(
                "VOID_ECONOMICS_NONZERO_NET_OR_COST_FAIL_CLOSED "
                "net_paper_units and paper_cost_units must be zero"
            )
        if (
            self.counts_toward_void_metric is not True
            or self.included_in_settled_non_void_denominator is not False
            or self.included_in_roi_denominator is not False
        ):
            raise ValueError(
                "VOID_ECONOMICS_DENOMINATOR_FAIL_CLOSED "
                "VOID counts toward the void metric only and is excluded "
                "from the settled non-void and ROI denominators"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_GRADING_ECONOMICS_SCHEMA,
            "prediction_row_id": self.prediction_row_id,
            "provider_namespace": self.provider_namespace,
            "provider_game_id": self.provider_game_id,
            "game_number": self.game_number,
            "stake_units": _void_decimal_text(self.stake_units),
            "returned_stake_units": _void_decimal_text(
                self.returned_stake_units
            ),
            "net_paper_units": _void_decimal_text(self.net_paper_units),
            "paper_cost_units": _void_decimal_text(self.paper_cost_units),
            "counts_toward_void_metric": self.counts_toward_void_metric,
            "included_in_settled_non_void_denominator": (
                self.included_in_settled_non_void_denominator
            ),
            "included_in_roi_denominator": self.included_in_roi_denominator,
        }


def _revalidate_void_authority(
    authority: NormalizedVoidAuthorityRecord,
) -> NormalizedVoidAuthorityRecord:
    """Re-check authority evidence so unparsed records cannot bypass it."""
    if not isinstance(authority, NormalizedVoidAuthorityRecord):
        raise RuntimeError("VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED")
    if authority.status != TERMINAL_NON_PLAYED_STATUS:
        raise RuntimeError("VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED")
    if authority.will_not_be_played_or_completed is not True:
        raise RuntimeError("VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED")
    if authority.terminal_reason not in VOID_TERMINAL_REASONS:
        raise RuntimeError("VOID_AUTHORITY_REASON_NOT_SUPPORTED_FAIL_CLOSED")
    return authority


def build_void_grading_economics_contract(
    authority: NormalizedVoidAuthorityRecord,
    *,
    stake_units: Decimal | str,
) -> VoidGradingEconomicsContract:
    """Build the VOID economics contract from authority evidence only.

    The authority record is re-validated here so a directly constructed
    (unparsed) record cannot bypass the terminal/attestation/reason
    checks. This grades and settles nothing: no settlement path consumes
    the returned contract yet (fail-closed, positions remain pending).
    """
    _revalidate_void_authority(authority)
    if isinstance(stake_units, bool):
        raise ValueError("stake_units must be a finite decimal")
    stake = _decimal(stake_units, field_name="stake_units")
    return VoidGradingEconomicsContract(
        prediction_row_id=authority.prediction_row_id,
        provider_namespace=authority.provider_namespace,
        provider_game_id=authority.provider_game_id,
        game_number=authority.game_number,
        stake_units=stake,
        returned_stake_units=stake,
        net_paper_units=Decimal("0"),
        paper_cost_units=Decimal("0"),
        counts_toward_void_metric=True,
        included_in_settled_non_void_denominator=False,
        included_in_roi_denominator=False,
    )


def _void_identity_id(
    *,
    prediction_row_id: str,
    provider_namespace: str,
    provider_game_id: str,
    game_number: int,
    game_type: str,
    terminal_reason: str,
    authority_status: str,
    settlement_status: str,
) -> str:
    """Deterministic VOID identity, mirroring the WIN/LOSS discipline.

    Like the WIN/LOSS settlement identity (position + provider game
    identity + status), the identity binds the position
    (``prediction_row_id``) to the provider game identity and the
    terminal/VOID statuses. Observation time and source identity are
    deliberately excluded so replaying the same terminal fact observed
    again is idempotent rather than a new identity.
    """
    canonical = (
        json.dumps(
            {
                "prediction_row_id": prediction_row_id,
                "provider_namespace": provider_namespace,
                "provider_game_id": provider_game_id,
                "game_number": game_number,
                "game_type": game_type,
                "terminal_reason": terminal_reason,
                "authority_status": authority_status,
                "settlement_status": settlement_status,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    return sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class VoidIdentityIdempotencyContract:
    """VOID identity/idempotency rules (contract only, design step 4).

    Pins what a future VOID grade must do about identity: the same
    position + provider game identity + terminal status always yields
    the same ``void_identity_id``, replaying it is an idempotent no-op,
    and a conflicting record (a later FINAL, a VOID after FINAL, or a
    different identity for the same position/game) is rejected rather
    than overwriting the frozen record. No settlement path consumes
    this contract yet, so building one settles nothing and positions on
    terminal non-played games remain pending. Inconsistent identity or
    policies fail closed at construction.
    """

    prediction_row_id: str
    provider_namespace: str
    provider_game_id: str
    game_number: int
    game_type: str
    terminal_reason: str
    authority_status: str
    settlement_status: str
    void_identity_id: str
    replay_policy: str
    conflict_policy: str
    overwrites_frozen_record: bool

    def __post_init__(self) -> None:
        _sha(self.prediction_row_id, field_name="prediction_row_id")
        _text(self.provider_namespace, field_name="provider_namespace")
        _text(self.provider_game_id, field_name="provider_game_id")
        _positive_int(self.game_number, field_name="game_number")
        _text(self.game_type, field_name="game_type")
        if self.authority_status != TERMINAL_NON_PLAYED_STATUS:
            raise ValueError("VOID_IDENTITY_NOT_TERMINAL_FAIL_CLOSED")
        if self.terminal_reason not in VOID_TERMINAL_REASONS:
            raise ValueError("VOID_IDENTITY_REASON_NOT_SUPPORTED_FAIL_CLOSED")
        if self.settlement_status != "VOID":
            raise ValueError("VOID_IDENTITY_STATUS_FAIL_CLOSED")
        if (
            self.replay_policy != VOID_REPLAY_POLICY
            or self.conflict_policy != VOID_CONFLICT_POLICY
            or self.overwrites_frozen_record is not False
        ):
            raise ValueError(
                "VOID_IDENTITY_POLICY_FAIL_CLOSED "
                "replay must be an idempotent no-op and conflicts must "
                "be rejected without overwriting the frozen record"
            )
        expected = _void_identity_id(
            prediction_row_id=self.prediction_row_id,
            provider_namespace=self.provider_namespace,
            provider_game_id=self.provider_game_id,
            game_number=self.game_number,
            game_type=self.game_type,
            terminal_reason=self.terminal_reason,
            authority_status=self.authority_status,
            settlement_status=self.settlement_status,
        )
        if self.void_identity_id != expected:
            raise ValueError(
                "VOID_IDENTITY_MISMATCH_FAIL_CLOSED "
                "void_identity_id does not match its identity fields"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_IDENTITY_IDEMPOTENCY_SCHEMA,
            "prediction_row_id": self.prediction_row_id,
            "provider_namespace": self.provider_namespace,
            "provider_game_id": self.provider_game_id,
            "game_number": self.game_number,
            "game_type": self.game_type,
            "terminal_reason": self.terminal_reason,
            "authority_status": self.authority_status,
            "settlement_status": self.settlement_status,
            "void_identity_id": self.void_identity_id,
            "replay_policy": self.replay_policy,
            "conflict_policy": self.conflict_policy,
            "overwrites_frozen_record": self.overwrites_frozen_record,
        }


def build_void_identity_idempotency_contract(
    authority: NormalizedVoidAuthorityRecord,
    economics: VoidGradingEconomicsContract,
) -> VoidIdentityIdempotencyContract:
    """Build the VOID identity contract from authority + economics.

    Both inputs are re-validated/bound here: the authority record must
    still be explicit terminal evidence, and the economics contract
    must name the same position and provider game, so an identity can
    never be minted for a different position than the pinned economics.
    This grades and settles nothing (fail-closed, positions pending).
    """
    _revalidate_void_authority(authority)
    if not isinstance(economics, VoidGradingEconomicsContract) or (
        economics.prediction_row_id != authority.prediction_row_id
        or economics.provider_namespace != authority.provider_namespace
        or economics.provider_game_id != authority.provider_game_id
        or economics.game_number != authority.game_number
    ):
        raise RuntimeError("VOID_IDENTITY_ECONOMICS_MISMATCH_FAIL_CLOSED")
    return VoidIdentityIdempotencyContract(
        prediction_row_id=authority.prediction_row_id,
        provider_namespace=authority.provider_namespace,
        provider_game_id=authority.provider_game_id,
        game_number=authority.game_number,
        game_type=authority.game_type,
        terminal_reason=authority.terminal_reason,
        authority_status=authority.status,
        settlement_status="VOID",
        void_identity_id=_void_identity_id(
            prediction_row_id=authority.prediction_row_id,
            provider_namespace=authority.provider_namespace,
            provider_game_id=authority.provider_game_id,
            game_number=authority.game_number,
            game_type=authority.game_type,
            terminal_reason=authority.terminal_reason,
            authority_status=authority.status,
            settlement_status="VOID",
        ),
        replay_policy=VOID_REPLAY_POLICY,
        conflict_policy=VOID_CONFLICT_POLICY,
        overwrites_frozen_record=False,
    )


def _same_position_or_game(
    left: VoidIdentityIdempotencyContract | NormalizedResultRecord,
    right: VoidIdentityIdempotencyContract | NormalizedResultRecord,
) -> bool:
    if left.prediction_row_id == right.prediction_row_id:
        return True
    return (
        left.provider_namespace == right.provider_namespace
        and left.provider_game_id == right.provider_game_id
        and left.game_number == right.game_number
        and left.game_type == right.game_type
    )


def classify_void_identity_replay(
    existing: VoidIdentityIdempotencyContract | NormalizedResultRecord,
    incoming: VoidIdentityIdempotencyContract | NormalizedResultRecord,
) -> str:
    """Classify a replay against a frozen VOID/FINAL identity.

    Returns ``IDEMPOTENT_REPLAY`` for the identical VOID identity and
    ``DISTINCT_IDENTITY`` for an unrelated position/game. A different
    VOID identity for the same position/game, a FINAL after VOID, or a
    VOID after FINAL raises instead of overwriting the frozen record.
    Contract only: this settles nothing.
    """
    for record in (existing, incoming):
        if not isinstance(
            record, (VoidIdentityIdempotencyContract, NormalizedResultRecord)
        ):
            raise RuntimeError("VOID_IDENTITY_RECORD_TYPE_FAIL_CLOSED")
    if isinstance(existing, VoidIdentityIdempotencyContract) and isinstance(
        incoming, VoidIdentityIdempotencyContract
    ):
        if existing.void_identity_id == incoming.void_identity_id:
            return "IDEMPOTENT_REPLAY"
        if _same_position_or_game(existing, incoming):
            raise RuntimeError("VOID_IDENTITY_CONFLICT_FAIL_CLOSED")
        return "DISTINCT_IDENTITY"
    if _same_position_or_game(existing, incoming):
        raise RuntimeError("VOID_IDENTITY_CONFLICTING_FINAL_FAIL_CLOSED")
    return "DISTINCT_IDENTITY"


@dataclass(frozen=True, slots=True)
class VoidDisclosureContract:
    """VOID disclosure rules (contract only, design step 5).

    Pins what every disclosure surface must say while VOID grading is
    not implemented: ``void_support`` is exactly
    ``VOID_SUPPORT_NOT_SUPPORTED`` and grading is disabled. The marker
    may only change in the same change that ships VOID grading, with
    a decision record and deliberate characterization-test updates --
    never silently, and never ahead of the grading it describes. No
    settlement path consumes this contract yet, so building one
    grades and settles nothing. Inconsistent disclosure fails closed
    at construction.
    """

    void_support: str
    void_grading_enabled: bool
    disclosure_change_policy: str
    characterization_tests_must_change_with_disclosure: bool

    def __post_init__(self) -> None:
        if self.void_support != VOID_SUPPORT_NOT_SUPPORTED:
            raise ValueError(
                "VOID_DISCLOSURE_SUPPORT_FAIL_CLOSED "
                "void_support must disclose that VOID grading is not "
                "supported by the current official result contract"
            )
        if self.void_grading_enabled is not False:
            raise ValueError(
                "VOID_DISCLOSURE_GRADING_ENABLED_FAIL_CLOSED "
                "VOID grading is not implemented and must not be "
                "disclosed as enabled"
            )
        if (
            self.disclosure_change_policy != VOID_DISCLOSURE_CHANGE_POLICY
            or self.characterization_tests_must_change_with_disclosure
            is not True
        ):
            raise ValueError(
                "VOID_DISCLOSURE_POLICY_FAIL_CLOSED "
                "void_support may only change with VOID grading, a "
                "decision record, and characterization-test updates"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_DISCLOSURE_SCHEMA,
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "disclosure_change_policy": self.disclosure_change_policy,
            "characterization_tests_must_change_with_disclosure": (
                self.characterization_tests_must_change_with_disclosure
            ),
        }


def build_void_disclosure_contract() -> VoidDisclosureContract:
    """Build the current VOID disclosure contract (design step 5).

    This is the disclosed state today, not a switch: it grades and
    settles nothing, enables no VOID settlement, and positions on
    terminal non-played games remain pending (fail-closed).
    """
    return VoidDisclosureContract(
        void_support=VOID_SUPPORT_NOT_SUPPORTED,
        void_grading_enabled=False,
        disclosure_change_policy=VOID_DISCLOSURE_CHANGE_POLICY,
        characterization_tests_must_change_with_disclosure=True,
    )


@dataclass(frozen=True, slots=True)
class VoidProspectiveEvaluationContract:
    """Prospective (shadow) VOID evaluation, contract only (Phase 11).

    Binds steps 1-5 into one pre-activation evidence record: given
    explicit terminal authority evidence, it reports the outcome VOID
    grading *would* produce if an owner later approved activation
    (stake returned, net/cost zero, void-metric only). It applies no
    settlement: ``settlement_applied`` is false, the position remains
    pending, ``void_grading_enabled`` is false, and owner approval is
    still required. No settlement path consumes this contract, and it
    has no settlement projection. Any claim that a settlement was
    applied, grading is enabled, or approval is unnecessary fails
    closed at construction.
    """

    prediction_row_id: str
    provider_namespace: str
    provider_game_id: str
    game_number: int
    void_identity_id: str
    stake_units: Decimal
    returned_stake_units: Decimal
    net_paper_units: Decimal
    paper_cost_units: Decimal
    counts_toward_void_metric: bool
    included_in_settled_non_void_denominator: bool
    included_in_roi_denominator: bool
    void_support: str
    void_grading_enabled: bool
    evaluation_mode: str
    prospective_outcome: str
    settlement_applied: bool
    position_remains_pending: bool
    requires_owner_approval: bool

    def __post_init__(self) -> None:
        _sha(self.prediction_row_id, field_name="prediction_row_id")
        _sha(self.void_identity_id, field_name="void_identity_id")
        _text(self.provider_namespace, field_name="provider_namespace")
        _text(self.provider_game_id, field_name="provider_game_id")
        _positive_int(self.game_number, field_name="game_number")
        for field_name in (
            "stake_units",
            "returned_stake_units",
            "net_paper_units",
            "paper_cost_units",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be a finite decimal")
            object.__setattr__(
                self, field_name, _decimal(value, field_name=field_name)
            )
        if self.stake_units <= 0 or (
            self.returned_stake_units != self.stake_units
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_ECONOMICS_FAIL_CLOSED "
                "prospective VOID must return the full positive stake"
            )
        if self.net_paper_units != 0 or self.paper_cost_units != 0:
            raise ValueError(
                "VOID_PROSPECTIVE_ECONOMICS_FAIL_CLOSED "
                "prospective VOID net_paper_units and paper_cost_units "
                "must be zero"
            )
        if (
            self.counts_toward_void_metric is not True
            or self.included_in_settled_non_void_denominator is not False
            or self.included_in_roi_denominator is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_DENOMINATOR_FAIL_CLOSED "
                "prospective VOID counts toward the void metric only"
            )
        if (
            self.void_support != VOID_SUPPORT_NOT_SUPPORTED
            or self.void_grading_enabled is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_DISCLOSURE_FAIL_CLOSED "
                "prospective evaluation must disclose VOID grading as "
                "not supported and not enabled"
            )
        if (
            self.evaluation_mode != VOID_PROSPECTIVE_EVALUATION_MODE
            or self.prospective_outcome != VOID_PROSPECTIVE_OUTCOME
            or self.settlement_applied is not False
            or self.position_remains_pending is not True
            or self.requires_owner_approval is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_NOT_SETTLED_FAIL_CLOSED "
                "prospective evaluation is shadow-only: it applies no "
                "settlement, the position remains pending, and owner "
                "approval is still required for activation"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_PROSPECTIVE_EVALUATION_SCHEMA,
            "prediction_row_id": self.prediction_row_id,
            "provider_namespace": self.provider_namespace,
            "provider_game_id": self.provider_game_id,
            "game_number": self.game_number,
            "void_identity_id": self.void_identity_id,
            "stake_units": _void_decimal_text(self.stake_units),
            "returned_stake_units": _void_decimal_text(
                self.returned_stake_units
            ),
            "net_paper_units": _void_decimal_text(self.net_paper_units),
            "paper_cost_units": _void_decimal_text(self.paper_cost_units),
            "counts_toward_void_metric": self.counts_toward_void_metric,
            "included_in_settled_non_void_denominator": (
                self.included_in_settled_non_void_denominator
            ),
            "included_in_roi_denominator": self.included_in_roi_denominator,
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "position_remains_pending": self.position_remains_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }


def build_void_prospective_evaluation_contract(
    authority: NormalizedVoidAuthorityRecord,
    economics: VoidGradingEconomicsContract,
    identity: VoidIdentityIdempotencyContract,
    disclosure: VoidDisclosureContract | None = None,
) -> VoidProspectiveEvaluationContract:
    """Build shadow VOID evaluation evidence from steps 1-5 contracts.

    Every input is re-validated and bound to the same position and
    provider game, so prospective evidence can never mix authority,
    economics, or identity from different positions. This grades and
    settles nothing: the position remains pending (fail-closed) until
    an owner-approved decision record and a separate activation change.
    """
    _revalidate_void_authority(authority)
    bound = (authority.prediction_row_id, authority.provider_namespace,
             authority.provider_game_id, authority.game_number)
    if not isinstance(economics, VoidGradingEconomicsContract) or (
        economics.prediction_row_id, economics.provider_namespace,
        economics.provider_game_id, economics.game_number,
    ) != bound:
        raise RuntimeError("VOID_PROSPECTIVE_ECONOMICS_MISMATCH_FAIL_CLOSED")
    if not isinstance(identity, VoidIdentityIdempotencyContract) or (
        identity.prediction_row_id, identity.provider_namespace,
        identity.provider_game_id, identity.game_number,
    ) != bound or (
        identity.game_type != authority.game_type
        or identity.terminal_reason != authority.terminal_reason
        or identity.authority_status != authority.status
    ):
        raise RuntimeError("VOID_PROSPECTIVE_IDENTITY_MISMATCH_FAIL_CLOSED")
    if disclosure is None:
        disclosure = build_void_disclosure_contract()
    if not isinstance(disclosure, VoidDisclosureContract):
        raise RuntimeError("VOID_PROSPECTIVE_DISCLOSURE_FAIL_CLOSED")
    return VoidProspectiveEvaluationContract(
        prediction_row_id=authority.prediction_row_id,
        provider_namespace=authority.provider_namespace,
        provider_game_id=authority.provider_game_id,
        game_number=authority.game_number,
        void_identity_id=identity.void_identity_id,
        stake_units=economics.stake_units,
        returned_stake_units=economics.returned_stake_units,
        net_paper_units=economics.net_paper_units,
        paper_cost_units=economics.paper_cost_units,
        counts_toward_void_metric=economics.counts_toward_void_metric,
        included_in_settled_non_void_denominator=(
            economics.included_in_settled_non_void_denominator
        ),
        included_in_roi_denominator=economics.included_in_roi_denominator,
        void_support=disclosure.void_support,
        void_grading_enabled=disclosure.void_grading_enabled,
        evaluation_mode=VOID_PROSPECTIVE_EVALUATION_MODE,
        prospective_outcome=VOID_PROSPECTIVE_OUTCOME,
        settlement_applied=False,
        position_remains_pending=True,
        requires_owner_approval=True,
    )


@dataclass(frozen=True, slots=True)
class VoidProspectiveEvaluationSummaryContract:
    """Enumerated-scope summary of shadow VOID evidence (Phase 12).

    Aggregates prospective evaluations for owner review over an
    explicitly enumerated scope: exact replays of the same
    ``void_identity_id`` count once (idempotent, design step 4), and
    the totals report the stake VOID grading *would* return if
    activated, at net/cost zero. It applies no settlement:
    ``settlement_applied`` is false, every position remains pending,
    ``void_grading_enabled`` is false, and owner approval is still
    required. No settlement path consumes this contract, and it has
    no settlement projection. Empty scope, non-canonical identity
    lists, inconsistent totals, or any settled/enabled claim fails
    closed at construction.
    """

    prediction_row_ids: tuple[str, ...]
    void_identity_ids: tuple[str, ...]
    would_be_void_count: int
    replayed_duplicate_count: int
    total_stake_units: Decimal
    total_returned_stake_units: Decimal
    total_net_paper_units: Decimal
    total_paper_cost_units: Decimal
    void_support: str
    void_grading_enabled: bool
    evaluation_mode: str
    prospective_outcome: str
    settlement_applied: bool
    positions_remain_pending: bool
    requires_owner_approval: bool

    def __post_init__(self) -> None:
        for field_name in ("prediction_row_ids", "void_identity_ids"):
            ids = getattr(self, field_name)
            if (
                not isinstance(ids, tuple)
                or not ids
                or tuple(sorted(set(ids))) != ids
            ):
                raise ValueError(
                    "VOID_PROSPECTIVE_SUMMARY_SCOPE_FAIL_CLOSED "
                    f"{field_name} must be a non-empty, sorted, "
                    "duplicate-free tuple enumerating the scope"
                )
            for value in ids:
                _sha(value, field_name=field_name)
        if (
            isinstance(self.would_be_void_count, bool)
            or not isinstance(self.would_be_void_count, int)
            or self.would_be_void_count != len(self.void_identity_ids)
            or len(self.prediction_row_ids) != len(self.void_identity_ids)
            or isinstance(self.replayed_duplicate_count, bool)
            or not isinstance(self.replayed_duplicate_count, int)
            or self.replayed_duplicate_count < 0
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_SUMMARY_SCOPE_FAIL_CLOSED "
                "would_be_void_count must match the enumerated "
                "identities and replayed_duplicate_count must be a "
                "non-negative integer"
            )
        for field_name in (
            "total_stake_units",
            "total_returned_stake_units",
            "total_net_paper_units",
            "total_paper_cost_units",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be a finite decimal")
            object.__setattr__(
                self, field_name, _decimal(value, field_name=field_name)
            )
        if self.total_stake_units <= 0 or (
            self.total_returned_stake_units != self.total_stake_units
        ) or self.total_net_paper_units != 0 or (
            self.total_paper_cost_units != 0
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_SUMMARY_ECONOMICS_FAIL_CLOSED "
                "prospective VOID summary must return the full "
                "positive total stake at net/cost zero"
            )
        if (
            self.void_support != VOID_SUPPORT_NOT_SUPPORTED
            or self.void_grading_enabled is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_SUMMARY_DISCLOSURE_FAIL_CLOSED "
                "prospective summary must disclose VOID grading as "
                "not supported and not enabled"
            )
        if (
            self.evaluation_mode != VOID_PROSPECTIVE_EVALUATION_MODE
            or self.prospective_outcome != VOID_PROSPECTIVE_OUTCOME
            or self.settlement_applied is not False
            or self.positions_remain_pending is not True
            or self.requires_owner_approval is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_SUMMARY_NOT_SETTLED_FAIL_CLOSED "
                "prospective summary is shadow-only: it applies no "
                "settlement, positions remain pending, and owner "
                "approval is still required for activation"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": (
                P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA
            ),
            "prediction_row_ids": list(self.prediction_row_ids),
            "void_identity_ids": list(self.void_identity_ids),
            "would_be_void_count": self.would_be_void_count,
            "replayed_duplicate_count": self.replayed_duplicate_count,
            "total_stake_units": _void_decimal_text(
                self.total_stake_units
            ),
            "total_returned_stake_units": _void_decimal_text(
                self.total_returned_stake_units
            ),
            "total_net_paper_units": _void_decimal_text(
                self.total_net_paper_units
            ),
            "total_paper_cost_units": _void_decimal_text(
                self.total_paper_cost_units
            ),
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "positions_remain_pending": self.positions_remain_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }


def build_void_prospective_evaluation_summary_contract(
    evaluations: Sequence[VoidProspectiveEvaluationContract],
) -> VoidProspectiveEvaluationSummaryContract:
    """Summarize shadow VOID evidence over an enumerated scope.

    Every evaluation is re-validated. An exact replay of the same
    ``void_identity_id`` is counted once and reported in
    ``replayed_duplicate_count`` (idempotent replay, design step 4);
    the same identity with different evidence, or a second identity
    for the same position, is rejected fail-closed rather than
    merged. An empty scope is rejected: prospective evidence for an
    owner decision must enumerate what it covers. This grades and
    settles nothing; positions remain pending (fail-closed) until an
    owner-approved decision record and a separate activation change.
    """
    if isinstance(evaluations, (str, bytes)) or not evaluations:
        raise RuntimeError(
            "VOID_PROSPECTIVE_SUMMARY_EMPTY_SCOPE_FAIL_CLOSED"
        )
    unique: dict[str, VoidProspectiveEvaluationContract] = {}
    identity_by_position: dict[str, str] = {}
    replayed = 0
    for evaluation in evaluations:
        if not isinstance(
            evaluation, VoidProspectiveEvaluationContract
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_SUMMARY_INVALID_EVALUATION_FAIL_CLOSED"
            )
        # Re-run construction checks so a record tampered with after
        # construction cannot enter the summary.
        evaluation = replace(evaluation)
        existing = unique.get(evaluation.void_identity_id)
        if existing is not None:
            if existing != evaluation:
                raise RuntimeError(
                    "VOID_PROSPECTIVE_SUMMARY_CONFLICT_FAIL_CLOSED"
                )
            replayed += 1
            continue
        bound_identity = identity_by_position.get(
            evaluation.prediction_row_id
        )
        if bound_identity is not None:
            raise RuntimeError(
                "VOID_PROSPECTIVE_SUMMARY_CONFLICT_FAIL_CLOSED"
            )
        unique[evaluation.void_identity_id] = evaluation
        identity_by_position[evaluation.prediction_row_id] = (
            evaluation.void_identity_id
        )
    total_stake = sum(
        (item.stake_units for item in unique.values()), Decimal("0")
    )
    return VoidProspectiveEvaluationSummaryContract(
        prediction_row_ids=tuple(sorted(identity_by_position)),
        void_identity_ids=tuple(sorted(unique)),
        would_be_void_count=len(unique),
        replayed_duplicate_count=replayed,
        total_stake_units=total_stake,
        total_returned_stake_units=sum(
            (item.returned_stake_units for item in unique.values()),
            Decimal("0"),
        ),
        total_net_paper_units=sum(
            (item.net_paper_units for item in unique.values()),
            Decimal("0"),
        ),
        total_paper_cost_units=sum(
            (item.paper_cost_units for item in unique.values()),
            Decimal("0"),
        ),
        void_support=VOID_SUPPORT_NOT_SUPPORTED,
        void_grading_enabled=False,
        evaluation_mode=VOID_PROSPECTIVE_EVALUATION_MODE,
        prospective_outcome=VOID_PROSPECTIVE_OUTCOME,
        settlement_applied=False,
        positions_remain_pending=True,
        requires_owner_approval=True,
    )


@dataclass(frozen=True, slots=True)
class VoidProspectiveScopeCoverageContract:
    """Exact scope-coverage evidence for shadow VOID summary (Phase 13).

    Binds a prospective summary to the explicitly enumerated set of
    positions an owner review claims to cover, so shadow evidence
    cannot silently omit a pending position or include one outside
    the declared scope: coverage is exact or it fails closed. It
    applies no settlement: ``settlement_applied`` is false, every
    position remains pending, ``void_grading_enabled`` is false, and
    owner approval is still required. No settlement path consumes
    this contract, and it has no settlement projection.
    """

    prediction_row_ids: tuple[str, ...]
    void_identity_ids: tuple[str, ...]
    would_be_void_count: int
    missing_prediction_row_ids: tuple[str, ...]
    unexpected_prediction_row_ids: tuple[str, ...]
    scope_complete: bool
    void_support: str
    void_grading_enabled: bool
    evaluation_mode: str
    prospective_outcome: str
    settlement_applied: bool
    positions_remain_pending: bool
    requires_owner_approval: bool

    def __post_init__(self) -> None:
        for field_name in ("prediction_row_ids", "void_identity_ids"):
            ids = getattr(self, field_name)
            if (
                not isinstance(ids, tuple)
                or not ids
                or tuple(sorted(set(ids))) != ids
            ):
                raise ValueError(
                    "VOID_PROSPECTIVE_COVERAGE_SCOPE_FAIL_CLOSED "
                    f"{field_name} must be a non-empty, sorted, "
                    "duplicate-free tuple enumerating the scope"
                )
            for value in ids:
                _sha(value, field_name=field_name)
        if (
            isinstance(self.would_be_void_count, bool)
            or not isinstance(self.would_be_void_count, int)
            or self.would_be_void_count != len(self.void_identity_ids)
            or len(self.prediction_row_ids) != len(self.void_identity_ids)
            or self.missing_prediction_row_ids != ()
            or self.unexpected_prediction_row_ids != ()
            or self.scope_complete is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED "
                "prospective scope coverage must be exact: no missing "
                "or unexpected positions"
            )
        if (
            self.void_support != VOID_SUPPORT_NOT_SUPPORTED
            or self.void_grading_enabled is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_COVERAGE_DISCLOSURE_FAIL_CLOSED "
                "prospective coverage must disclose VOID grading as "
                "not supported and not enabled"
            )
        if (
            self.evaluation_mode != VOID_PROSPECTIVE_EVALUATION_MODE
            or self.prospective_outcome != VOID_PROSPECTIVE_OUTCOME
            or self.settlement_applied is not False
            or self.positions_remain_pending is not True
            or self.requires_owner_approval is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_COVERAGE_NOT_SETTLED_FAIL_CLOSED "
                "prospective coverage is shadow-only: it applies no "
                "settlement, positions remain pending, and owner "
                "approval is still required for activation"
            )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA,
            "prediction_row_ids": list(self.prediction_row_ids),
            "void_identity_ids": list(self.void_identity_ids),
            "would_be_void_count": self.would_be_void_count,
            "missing_prediction_row_ids": list(
                self.missing_prediction_row_ids
            ),
            "unexpected_prediction_row_ids": list(
                self.unexpected_prediction_row_ids
            ),
            "scope_complete": self.scope_complete,
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "positions_remain_pending": self.positions_remain_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }


def build_void_prospective_scope_coverage_contract(
    summary: VoidProspectiveEvaluationSummaryContract,
    expected_prediction_row_ids: Sequence[str],
) -> VoidProspectiveScopeCoverageContract:
    """Prove a shadow summary covers exactly its declared scope.

    The summary is re-validated and the expected scope must be a
    non-empty, duplicate-free enumeration. Any position missing from
    the summary, or present in it but outside the declared scope,
    is rejected fail-closed rather than reported as partial
    evidence an owner could mistake for complete coverage. This
    grades and settles nothing; positions remain pending.
    """
    if not isinstance(summary, VoidProspectiveEvaluationSummaryContract):
        raise RuntimeError(
            "VOID_PROSPECTIVE_COVERAGE_INVALID_SUMMARY_FAIL_CLOSED"
        )
    summary = replace(summary)
    if isinstance(expected_prediction_row_ids, (str, bytes)) or not (
        expected_prediction_row_ids
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_COVERAGE_EMPTY_SCOPE_FAIL_CLOSED"
        )
    expected = tuple(expected_prediction_row_ids)
    for value in expected:
        _sha(value, field_name="expected_prediction_row_ids")
    if len(set(expected)) != len(expected):
        raise RuntimeError(
            "VOID_PROSPECTIVE_COVERAGE_DUPLICATE_SCOPE_FAIL_CLOSED"
        )
    missing = tuple(sorted(set(expected) - set(summary.prediction_row_ids)))
    unexpected = tuple(
        sorted(set(summary.prediction_row_ids) - set(expected))
    )
    if missing or unexpected:
        raise RuntimeError(
            "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED "
            f"missing={list(missing)} unexpected={list(unexpected)}"
        )
    return VoidProspectiveScopeCoverageContract(
        prediction_row_ids=summary.prediction_row_ids,
        void_identity_ids=summary.void_identity_ids,
        would_be_void_count=summary.would_be_void_count,
        missing_prediction_row_ids=(),
        unexpected_prediction_row_ids=(),
        scope_complete=True,
        void_support=VOID_SUPPORT_NOT_SUPPORTED,
        void_grading_enabled=False,
        evaluation_mode=VOID_PROSPECTIVE_EVALUATION_MODE,
        prospective_outcome=VOID_PROSPECTIVE_OUTCOME,
        settlement_applied=False,
        positions_remain_pending=True,
        requires_owner_approval=True,
    )


def _void_evidence_digest(
    summary_payload: Mapping[str, Any],
    coverage_payload: Mapping[str, Any],
) -> str:
    canonical = json.dumps(
        {"summary": summary_payload, "coverage": coverage_payload},
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class VoidProspectiveEvidenceManifestContract:
    """Tamper-evident manifest of shadow VOID evidence (Phase 14).

    Binds a prospective summary (totals, replay count) to its exact
    scope-coverage proof (same positions, identities, and count) and
    pins both payloads under one canonical ``evidence_digest``, so
    owner-review evidence cannot swap totals or coverage after the
    fact without the digest mismatching. It applies no settlement:
    ``settlement_applied`` is false, every position remains pending,
    ``void_grading_enabled`` is false, and owner approval is still
    required. No settlement path consumes this contract, and it has
    no settlement projection.
    """

    prediction_row_ids: tuple[str, ...]
    void_identity_ids: tuple[str, ...]
    would_be_void_count: int
    replayed_duplicate_count: int
    total_stake_units: Decimal
    total_returned_stake_units: Decimal
    total_net_paper_units: Decimal
    total_paper_cost_units: Decimal
    scope_complete: bool
    summary_schema_version: str
    coverage_schema_version: str
    evidence_digest: str
    void_support: str
    void_grading_enabled: bool
    evaluation_mode: str
    prospective_outcome: str
    settlement_applied: bool
    positions_remain_pending: bool
    requires_owner_approval: bool

    def __post_init__(self) -> None:
        for field_name in ("prediction_row_ids", "void_identity_ids"):
            ids = getattr(self, field_name)
            if (
                not isinstance(ids, tuple)
                or not ids
                or tuple(sorted(set(ids))) != ids
            ):
                raise ValueError(
                    "VOID_PROSPECTIVE_MANIFEST_SCOPE_FAIL_CLOSED "
                    f"{field_name} must be a non-empty, sorted, "
                    "duplicate-free tuple enumerating the scope"
                )
            for value in ids:
                _sha(value, field_name=field_name)
        if (
            isinstance(self.would_be_void_count, bool)
            or not isinstance(self.would_be_void_count, int)
            or self.would_be_void_count != len(self.void_identity_ids)
            or len(self.prediction_row_ids) != len(self.void_identity_ids)
            or isinstance(self.replayed_duplicate_count, bool)
            or not isinstance(self.replayed_duplicate_count, int)
            or self.replayed_duplicate_count < 0
            or self.scope_complete is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_SCOPE_FAIL_CLOSED "
                "manifest counts must match the enumerated scope and "
                "coverage must be exact"
            )
        for field_name in (
            "total_stake_units",
            "total_returned_stake_units",
            "total_net_paper_units",
            "total_paper_cost_units",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be a finite decimal")
            object.__setattr__(
                self, field_name, _decimal(value, field_name=field_name)
            )
        if self.total_stake_units <= 0 or (
            self.total_returned_stake_units != self.total_stake_units
        ) or self.total_net_paper_units != 0 or (
            self.total_paper_cost_units != 0
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_ECONOMICS_FAIL_CLOSED "
                "prospective VOID manifest must return the full "
                "positive total stake at net/cost zero"
            )
        if (
            self.summary_schema_version
            != P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA
            or self.coverage_schema_version
            != P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_SCHEMA_FAIL_CLOSED "
                "manifest must bind the pinned summary and coverage "
                "schema versions"
            )
        if (
            self.void_support != VOID_SUPPORT_NOT_SUPPORTED
            or self.void_grading_enabled is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_DISCLOSURE_FAIL_CLOSED "
                "prospective manifest must disclose VOID grading as "
                "not supported and not enabled"
            )
        if (
            self.evaluation_mode != VOID_PROSPECTIVE_EVALUATION_MODE
            or self.prospective_outcome != VOID_PROSPECTIVE_OUTCOME
            or self.settlement_applied is not False
            or self.positions_remain_pending is not True
            or self.requires_owner_approval is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED "
                "prospective manifest is shadow-only: it applies no "
                "settlement, positions remain pending, and owner "
                "approval is still required for activation"
            )
        _sha(self.evidence_digest, field_name="evidence_digest")
        if self.evidence_digest != _void_evidence_digest(
            self._summary_payload(), self._coverage_payload()
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_DIGEST_FAIL_CLOSED "
                "evidence_digest does not match the bound summary "
                "and coverage payloads"
            )

    def _summary_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.summary_schema_version,
            "prediction_row_ids": list(self.prediction_row_ids),
            "void_identity_ids": list(self.void_identity_ids),
            "would_be_void_count": self.would_be_void_count,
            "replayed_duplicate_count": self.replayed_duplicate_count,
            "total_stake_units": _void_decimal_text(
                self.total_stake_units
            ),
            "total_returned_stake_units": _void_decimal_text(
                self.total_returned_stake_units
            ),
            "total_net_paper_units": _void_decimal_text(
                self.total_net_paper_units
            ),
            "total_paper_cost_units": _void_decimal_text(
                self.total_paper_cost_units
            ),
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "positions_remain_pending": self.positions_remain_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }

    def _coverage_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.coverage_schema_version,
            "prediction_row_ids": list(self.prediction_row_ids),
            "void_identity_ids": list(self.void_identity_ids),
            "would_be_void_count": self.would_be_void_count,
            "missing_prediction_row_ids": [],
            "unexpected_prediction_row_ids": [],
            "scope_complete": self.scope_complete,
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "positions_remain_pending": self.positions_remain_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": (
                P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA
            ),
            "prediction_row_ids": list(self.prediction_row_ids),
            "void_identity_ids": list(self.void_identity_ids),
            "would_be_void_count": self.would_be_void_count,
            "replayed_duplicate_count": self.replayed_duplicate_count,
            "total_stake_units": _void_decimal_text(
                self.total_stake_units
            ),
            "total_returned_stake_units": _void_decimal_text(
                self.total_returned_stake_units
            ),
            "total_net_paper_units": _void_decimal_text(
                self.total_net_paper_units
            ),
            "total_paper_cost_units": _void_decimal_text(
                self.total_paper_cost_units
            ),
            "scope_complete": self.scope_complete,
            "summary_schema_version": self.summary_schema_version,
            "coverage_schema_version": self.coverage_schema_version,
            "evidence_digest": self.evidence_digest,
            "void_support": self.void_support,
            "void_grading_enabled": self.void_grading_enabled,
            "evaluation_mode": self.evaluation_mode,
            "prospective_outcome": self.prospective_outcome,
            "settlement_applied": self.settlement_applied,
            "positions_remain_pending": self.positions_remain_pending,
            "requires_owner_approval": self.requires_owner_approval,
        }


def build_void_prospective_evidence_manifest_contract(
    summary: VoidProspectiveEvaluationSummaryContract,
    coverage: VoidProspectiveScopeCoverageContract,
) -> VoidProspectiveEvidenceManifestContract:
    """Bind shadow summary + exact coverage into one manifest.

    Both inputs are re-validated and must describe the same scope
    (positions, identities, count); a summary paired with coverage
    proven for a different scope is rejected fail-closed rather
    than presented as complete owner-review evidence. The manifest
    grades and settles nothing; positions remain pending.
    """
    if not isinstance(summary, VoidProspectiveEvaluationSummaryContract):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_INVALID_SUMMARY_FAIL_CLOSED"
        )
    if not isinstance(coverage, VoidProspectiveScopeCoverageContract):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_INVALID_COVERAGE_FAIL_CLOSED"
        )
    summary = replace(summary)
    coverage = replace(coverage)
    if (
        summary.prediction_row_ids != coverage.prediction_row_ids
        or summary.void_identity_ids != coverage.void_identity_ids
        or summary.would_be_void_count != coverage.would_be_void_count
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_SCOPE_MISMATCH_FAIL_CLOSED"
        )
    return VoidProspectiveEvidenceManifestContract(
        prediction_row_ids=summary.prediction_row_ids,
        void_identity_ids=summary.void_identity_ids,
        would_be_void_count=summary.would_be_void_count,
        replayed_duplicate_count=summary.replayed_duplicate_count,
        total_stake_units=summary.total_stake_units,
        total_returned_stake_units=summary.total_returned_stake_units,
        total_net_paper_units=summary.total_net_paper_units,
        total_paper_cost_units=summary.total_paper_cost_units,
        scope_complete=coverage.scope_complete,
        summary_schema_version=(
            P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA
        ),
        coverage_schema_version=(
            P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA
        ),
        evidence_digest=_void_evidence_digest(
            summary.to_payload(), coverage.to_payload()
        ),
        void_support=VOID_SUPPORT_NOT_SUPPORTED,
        void_grading_enabled=False,
        evaluation_mode=VOID_PROSPECTIVE_EVALUATION_MODE,
        prospective_outcome=VOID_PROSPECTIVE_OUTCOME,
        settlement_applied=False,
        positions_remain_pending=True,
        requires_owner_approval=True,
    )


def parse_void_prospective_evidence_manifest_payload(
    payload: Mapping[str, Any],
) -> VoidProspectiveEvidenceManifestContract:
    """Re-validate a serialized shadow VOID evidence manifest.

    Owner-review evidence may be stored and re-read later; parsing
    it back must not trust the file. The payload must carry exactly
    the manifest keys (no missing or extra fields, so no settled
    outcome can be smuggled alongside), with JSON-native types and
    canonical decimal text, and the contract constructor then
    re-checks scope, economics, disclosure, not-settled state, and
    the evidence digest. Any deviation fails closed. Parsing
    grades and settles nothing; positions remain pending and owner
    approval is still required.
    """
    if not isinstance(payload, Mapping):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_INVALID_FAIL_CLOSED"
        )
    expected_keys = {
        "schema_version",
        "prediction_row_ids",
        "void_identity_ids",
        "would_be_void_count",
        "replayed_duplicate_count",
        "total_stake_units",
        "total_returned_stake_units",
        "total_net_paper_units",
        "total_paper_cost_units",
        "scope_complete",
        "summary_schema_version",
        "coverage_schema_version",
        "evidence_digest",
        "void_support",
        "void_grading_enabled",
        "evaluation_mode",
        "prospective_outcome",
        "settlement_applied",
        "positions_remain_pending",
        "requires_owner_approval",
    }
    if set(payload) != expected_keys:
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_KEYS_FAIL_CLOSED"
        )
    if (
        payload["schema_version"]
        != P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_SCHEMA_FAIL_CLOSED"
        )
    for field_name in ("prediction_row_ids", "void_identity_ids"):
        ids = payload[field_name]
        if not isinstance(ids, list) or not all(
            isinstance(value, str) for value in ids
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_TYPE_FAIL_CLOSED"
            )
    for field_name in (
        "total_stake_units",
        "total_returned_stake_units",
        "total_net_paper_units",
        "total_paper_cost_units",
    ):
        # Decimal totals are canonical text in the payload; a JSON
        # number would silently coerce through binary float.
        if not isinstance(payload[field_name], str):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_TYPE_FAIL_CLOSED"
            )
    manifest = VoidProspectiveEvidenceManifestContract(
        prediction_row_ids=tuple(payload["prediction_row_ids"]),
        void_identity_ids=tuple(payload["void_identity_ids"]),
        would_be_void_count=payload["would_be_void_count"],
        replayed_duplicate_count=payload["replayed_duplicate_count"],
        total_stake_units=_decimal(
            payload["total_stake_units"], field_name="total_stake_units"
        ),
        total_returned_stake_units=_decimal(
            payload["total_returned_stake_units"],
            field_name="total_returned_stake_units",
        ),
        total_net_paper_units=_decimal(
            payload["total_net_paper_units"],
            field_name="total_net_paper_units",
        ),
        total_paper_cost_units=_decimal(
            payload["total_paper_cost_units"],
            field_name="total_paper_cost_units",
        ),
        scope_complete=payload["scope_complete"],
        summary_schema_version=payload["summary_schema_version"],
        coverage_schema_version=payload["coverage_schema_version"],
        evidence_digest=payload["evidence_digest"],
        void_support=payload["void_support"],
        void_grading_enabled=payload["void_grading_enabled"],
        evaluation_mode=payload["evaluation_mode"],
        prospective_outcome=payload["prospective_outcome"],
        settlement_applied=payload["settlement_applied"],
        positions_remain_pending=payload["positions_remain_pending"],
        requires_owner_approval=payload["requires_owner_approval"],
    )
    if manifest.to_payload() != dict(payload):
        # Reject non-canonical representations (e.g. "3.50" for
        # "3.5") so one evidence set has exactly one payload form.
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_NONCANONICAL_FAIL_CLOSED"
        )
    return manifest


def classify_void_prospective_evidence_manifest_replay(
    existing: VoidProspectiveEvidenceManifestContract,
    incoming: VoidProspectiveEvidenceManifestContract,
) -> str:
    """Classify re-submitted shadow VOID evidence (Phase 16).

    Owner-review evidence is frozen once recorded: re-submitting the
    identical manifest (same payload and ``evidence_digest``) is an
    ``IDEMPOTENT_REPLAY`` no-op, and a manifest over a disjoint scope
    is ``DISTINCT_EVIDENCE``. A different manifest whose scope
    overlaps the frozen one -- same positions with different totals,
    identities, or replay count, or only partially overlapping --
    is rejected fail-closed instead of silently replacing the
    evidence an owner already reviewed. Both manifests are
    re-validated first, so a tampered or settled claim never
    classifies as a replay. Contract only: this grades and settles
    nothing, positions remain pending, and owner approval is still
    required for activation.
    """
    for manifest in (existing, incoming):
        if not isinstance(
            manifest, VoidProspectiveEvidenceManifestContract
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REPLAY_INVALID_FAIL_CLOSED"
            )
    existing = replace(existing)
    incoming = replace(incoming)
    if existing.to_payload() == incoming.to_payload():
        return "IDEMPOTENT_REPLAY"
    if set(existing.prediction_row_ids) & set(
        incoming.prediction_row_ids
    ) or set(existing.void_identity_ids) & set(
        incoming.void_identity_ids
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_CONFLICT_FAIL_CLOSED"
        )
    return "DISTINCT_EVIDENCE"


def _void_manifest_registry_digest(
    core_payload: Mapping[str, Any],
) -> str:
    canonical = json.dumps(
        dict(core_payload), sort_keys=True, separators=(",", ":")
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _void_manifest_registry_core_payload(
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Canonical registry payload the digest binds (sans digest)."""
    return {
        "schema_version": (
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA
        ),
        "manifest_schema_version": fields["manifest_schema_version"],
        "manifest_evidence_digests": list(
            fields["manifest_evidence_digests"]
        ),
        "manifest_count": fields["manifest_count"],
        "replayed_manifest_count": fields["replayed_manifest_count"],
        "prediction_row_ids": list(fields["prediction_row_ids"]),
        "void_identity_ids": list(fields["void_identity_ids"]),
        "would_be_void_count": fields["would_be_void_count"],
        "total_stake_units": _void_decimal_text(
            fields["total_stake_units"]
        ),
        "total_returned_stake_units": _void_decimal_text(
            fields["total_returned_stake_units"]
        ),
        "total_net_paper_units": _void_decimal_text(
            fields["total_net_paper_units"]
        ),
        "total_paper_cost_units": _void_decimal_text(
            fields["total_paper_cost_units"]
        ),
        "void_support": fields["void_support"],
        "void_grading_enabled": fields["void_grading_enabled"],
        "evaluation_mode": fields["evaluation_mode"],
        "prospective_outcome": fields["prospective_outcome"],
        "settlement_applied": fields["settlement_applied"],
        "positions_remain_pending": fields["positions_remain_pending"],
        "requires_owner_approval": fields["requires_owner_approval"],
    }


@dataclass(frozen=True, slots=True)
class VoidProspectiveEvidenceManifestRegistryContract:
    """Registry of frozen shadow VOID evidence manifests (Phase 17).

    Owner review may accumulate several evidence manifests (e.g. one
    per enumerated scope). The registry pins that set as one
    tamper-evident record: distinct manifests must cover pairwise
    disjoint scopes (Phase 16 classification), exact re-submissions
    count once and are reported as ``replayed_manifest_count``, and
    ``registry_digest`` binds the sorted manifest evidence digests
    to the union scope and totals, so no manifest, position, or
    total can be swapped after the fact without the digest
    mismatching. It applies no settlement: ``settlement_applied``
    is false, every position remains pending,
    ``void_grading_enabled`` is false, and owner approval is still
    required. No settlement path consumes this contract, and it has
    no settlement projection.
    """

    manifest_evidence_digests: tuple[str, ...]
    manifest_count: int
    replayed_manifest_count: int
    prediction_row_ids: tuple[str, ...]
    void_identity_ids: tuple[str, ...]
    would_be_void_count: int
    total_stake_units: Decimal
    total_returned_stake_units: Decimal
    total_net_paper_units: Decimal
    total_paper_cost_units: Decimal
    manifest_schema_version: str
    registry_digest: str
    void_support: str
    void_grading_enabled: bool
    evaluation_mode: str
    prospective_outcome: str
    settlement_applied: bool
    positions_remain_pending: bool
    requires_owner_approval: bool

    def __post_init__(self) -> None:
        for field_name in (
            "manifest_evidence_digests",
            "prediction_row_ids",
            "void_identity_ids",
        ):
            ids = getattr(self, field_name)
            if (
                not isinstance(ids, tuple)
                or not ids
                or tuple(sorted(set(ids))) != ids
            ):
                raise ValueError(
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED "
                    f"{field_name} must be a non-empty, sorted, "
                    "duplicate-free tuple enumerating the registry"
                )
            for value in ids:
                _sha(value, field_name=field_name)
        if (
            isinstance(self.manifest_count, bool)
            or not isinstance(self.manifest_count, int)
            or self.manifest_count != len(self.manifest_evidence_digests)
            or isinstance(self.replayed_manifest_count, bool)
            or not isinstance(self.replayed_manifest_count, int)
            or self.replayed_manifest_count < 0
            or isinstance(self.would_be_void_count, bool)
            or not isinstance(self.would_be_void_count, int)
            or self.would_be_void_count != len(self.void_identity_ids)
            or len(self.prediction_row_ids) != len(self.void_identity_ids)
            or self.would_be_void_count < self.manifest_count
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED "
                "registry counts must match the enumerated manifests "
                "and union scope"
            )
        for field_name in (
            "total_stake_units",
            "total_returned_stake_units",
            "total_net_paper_units",
            "total_paper_cost_units",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise ValueError(f"{field_name} must be a finite decimal")
            object.__setattr__(
                self, field_name, _decimal(value, field_name=field_name)
            )
        if self.total_stake_units <= 0 or (
            self.total_returned_stake_units != self.total_stake_units
        ) or self.total_net_paper_units != 0 or (
            self.total_paper_cost_units != 0
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_ECONOMICS_FAIL_CLOSED "
                "prospective VOID registry must return the full "
                "positive total stake at net/cost zero"
            )
        if (
            self.manifest_schema_version
            != P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCHEMA_FAIL_CLOSED "
                "registry must bind the pinned manifest schema version"
            )
        if (
            self.void_support != VOID_SUPPORT_NOT_SUPPORTED
            or self.void_grading_enabled is not False
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DISCLOSURE_FAIL_CLOSED "
                "prospective registry must disclose VOID grading as "
                "not supported and not enabled"
            )
        if (
            self.evaluation_mode != VOID_PROSPECTIVE_EVALUATION_MODE
            or self.prospective_outcome != VOID_PROSPECTIVE_OUTCOME
            or self.settlement_applied is not False
            or self.positions_remain_pending is not True
            or self.requires_owner_approval is not True
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED "
                "prospective registry is shadow-only: it applies no "
                "settlement, positions remain pending, and owner "
                "approval is still required for activation"
            )
        _sha(self.registry_digest, field_name="registry_digest")
        if self.registry_digest != _void_manifest_registry_digest(
            self._core_payload()
        ):
            raise ValueError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED "
                "registry_digest does not match the bound manifests, "
                "union scope, and totals"
            )

    def _core_payload(self) -> dict[str, Any]:
        return _void_manifest_registry_core_payload(
            {
                name: getattr(self, name)
                for name in (
                    "manifest_schema_version",
                    "manifest_evidence_digests",
                    "manifest_count",
                    "replayed_manifest_count",
                    "prediction_row_ids",
                    "void_identity_ids",
                    "would_be_void_count",
                    "total_stake_units",
                    "total_returned_stake_units",
                    "total_net_paper_units",
                    "total_paper_cost_units",
                    "void_support",
                    "void_grading_enabled",
                    "evaluation_mode",
                    "prospective_outcome",
                    "settlement_applied",
                    "positions_remain_pending",
                    "requires_owner_approval",
                )
            }
        )

    def to_payload(self) -> dict[str, Any]:
        payload = self._core_payload()
        payload["registry_digest"] = self.registry_digest
        return payload


def build_void_prospective_evidence_manifest_registry_contract(
    manifests: Sequence[VoidProspectiveEvidenceManifestContract],
) -> VoidProspectiveEvidenceManifestRegistryContract:
    """Pin a set of frozen shadow VOID manifests as one registry.

    Every manifest is re-validated first. Exact re-submissions of
    the same evidence count once (reported as
    ``replayed_manifest_count``); distinct manifests must be
    pairwise scope-disjoint under Phase 16 classification, so
    different evidence overlapping any frozen scope is rejected
    fail-closed instead of double-counting or replacing reviewed
    evidence. Input order does not matter: manifests are pinned in
    sorted evidence-digest order. The registry grades and settles
    nothing; positions remain pending and owner approval is still
    required.
    """
    if isinstance(manifests, (str, bytes)) or not isinstance(
        manifests, Sequence
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_INVALID_FAIL_CLOSED"
        )
    if not manifests:
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_EMPTY_FAIL_CLOSED"
        )
    validated: list[VoidProspectiveEvidenceManifestContract] = []
    for manifest in manifests:
        if not isinstance(
            manifest, VoidProspectiveEvidenceManifestContract
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_INVALID_FAIL_CLOSED"
            )
        validated.append(replace(manifest))
    distinct: list[VoidProspectiveEvidenceManifestContract] = []
    replayed = 0
    for manifest in validated:
        is_replay = False
        for existing in distinct:
            classification = (
                classify_void_prospective_evidence_manifest_replay(
                    existing, manifest
                )
            )
            if classification == "IDEMPOTENT_REPLAY":
                is_replay = True
                break
        if is_replay:
            replayed += 1
        else:
            distinct.append(manifest)
    distinct.sort(key=lambda item: item.evidence_digest)
    fields: dict[str, Any] = {
        "manifest_evidence_digests": tuple(
            item.evidence_digest for item in distinct
        ),
        "manifest_count": len(distinct),
        "replayed_manifest_count": replayed,
        "prediction_row_ids": tuple(
            sorted(
                row_id
                for item in distinct
                for row_id in item.prediction_row_ids
            )
        ),
        "void_identity_ids": tuple(
            sorted(
                identity_id
                for item in distinct
                for identity_id in item.void_identity_ids
            )
        ),
        "would_be_void_count": sum(
            item.would_be_void_count for item in distinct
        ),
        "total_stake_units": sum(
            (item.total_stake_units for item in distinct), Decimal("0")
        ),
        "total_returned_stake_units": sum(
            (item.total_returned_stake_units for item in distinct),
            Decimal("0"),
        ),
        "total_net_paper_units": sum(
            (item.total_net_paper_units for item in distinct),
            Decimal("0"),
        ),
        "total_paper_cost_units": sum(
            (item.total_paper_cost_units for item in distinct),
            Decimal("0"),
        ),
        "manifest_schema_version": (
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA
        ),
        "void_support": VOID_SUPPORT_NOT_SUPPORTED,
        "void_grading_enabled": False,
        "evaluation_mode": VOID_PROSPECTIVE_EVALUATION_MODE,
        "prospective_outcome": VOID_PROSPECTIVE_OUTCOME,
        "settlement_applied": False,
        "positions_remain_pending": True,
        "requires_owner_approval": True,
    }
    # Digest the same core payload the constructor re-checks, so a
    # tampered registry cannot be constructed around swapped totals.
    fields["registry_digest"] = _void_manifest_registry_digest(
        _void_manifest_registry_core_payload(fields)
    )
    return VoidProspectiveEvidenceManifestRegistryContract(**fields)


def parse_void_prospective_evidence_manifest_registry_payload(
    payload: Mapping[str, Any],
) -> VoidProspectiveEvidenceManifestRegistryContract:
    """Re-validate a serialized shadow VOID evidence registry.

    A registry may be stored and re-read later for owner review;
    parsing it back must not trust the file (Phase 18, mirroring
    the Phase 15 manifest parser). The payload must carry exactly
    the registry keys (no missing or extra fields, so no settled
    outcome can be smuggled alongside), with JSON-native types and
    canonical decimal text, and the contract constructor then
    re-checks manifest/union scope, counts, economics, disclosure,
    not-settled state, and the registry digest. Any deviation
    fails closed. Parsing grades and settles nothing; positions
    remain pending and owner approval is still required.
    """
    if not isinstance(payload, Mapping):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_INVALID_FAIL_CLOSED"
        )
    expected_keys = {
        "schema_version",
        "manifest_schema_version",
        "manifest_evidence_digests",
        "manifest_count",
        "replayed_manifest_count",
        "prediction_row_ids",
        "void_identity_ids",
        "would_be_void_count",
        "total_stake_units",
        "total_returned_stake_units",
        "total_net_paper_units",
        "total_paper_cost_units",
        "void_support",
        "void_grading_enabled",
        "evaluation_mode",
        "prospective_outcome",
        "settlement_applied",
        "positions_remain_pending",
        "requires_owner_approval",
        "registry_digest",
    }
    if set(payload) != expected_keys:
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_KEYS_FAIL_CLOSED"
        )
    if (
        payload["schema_version"]
        != P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_SCHEMA_FAIL_CLOSED"
        )
    for field_name in (
        "manifest_evidence_digests",
        "prediction_row_ids",
        "void_identity_ids",
    ):
        ids = payload[field_name]
        if not isinstance(ids, list) or not all(
            isinstance(value, str) for value in ids
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_TYPE_FAIL_CLOSED"
            )
    for field_name in (
        "total_stake_units",
        "total_returned_stake_units",
        "total_net_paper_units",
        "total_paper_cost_units",
    ):
        # Decimal totals are canonical text in the payload; a JSON
        # number would silently coerce through binary float.
        if not isinstance(payload[field_name], str):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_TYPE_FAIL_CLOSED"
            )
    registry = VoidProspectiveEvidenceManifestRegistryContract(
        manifest_evidence_digests=tuple(
            payload["manifest_evidence_digests"]
        ),
        manifest_count=payload["manifest_count"],
        replayed_manifest_count=payload["replayed_manifest_count"],
        prediction_row_ids=tuple(payload["prediction_row_ids"]),
        void_identity_ids=tuple(payload["void_identity_ids"]),
        would_be_void_count=payload["would_be_void_count"],
        total_stake_units=_decimal(
            payload["total_stake_units"], field_name="total_stake_units"
        ),
        total_returned_stake_units=_decimal(
            payload["total_returned_stake_units"],
            field_name="total_returned_stake_units",
        ),
        total_net_paper_units=_decimal(
            payload["total_net_paper_units"],
            field_name="total_net_paper_units",
        ),
        total_paper_cost_units=_decimal(
            payload["total_paper_cost_units"],
            field_name="total_paper_cost_units",
        ),
        manifest_schema_version=payload["manifest_schema_version"],
        registry_digest=payload["registry_digest"],
        void_support=payload["void_support"],
        void_grading_enabled=payload["void_grading_enabled"],
        evaluation_mode=payload["evaluation_mode"],
        prospective_outcome=payload["prospective_outcome"],
        settlement_applied=payload["settlement_applied"],
        positions_remain_pending=payload["positions_remain_pending"],
        requires_owner_approval=payload["requires_owner_approval"],
    )
    if registry.to_payload() != dict(payload):
        # Reject non-canonical representations (e.g. "5.50" for
        # "5.5") so one registry has exactly one payload form.
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_NONCANONICAL_FAIL_CLOSED"
        )
    return registry


def classify_void_prospective_evidence_manifest_registry_replay(
    existing: VoidProspectiveEvidenceManifestRegistryContract,
    incoming: VoidProspectiveEvidenceManifestRegistryContract,
) -> str:
    """Classify a re-submitted shadow VOID evidence registry (Phase 19).

    A frozen registry is the pinned set of evidence an owner
    reviewed (Phase 17), re-readable via its strict payload parser
    (Phase 18); re-submitting it must follow the Phase 16 manifest
    discipline at registry level. The identical registry (same
    payload and ``registry_digest``, including replay count) is an
    ``IDEMPOTENT_REPLAY`` no-op, and a registry over a fully
    disjoint scope -- no shared manifest digest, prediction row, or
    void identity -- is ``DISTINCT_EVIDENCE``. Anything else that
    overlaps the frozen registry (a subset or superset, the same
    manifests recorded with a different replay count, or different
    evidence over shared positions) is rejected fail-closed instead
    of silently replacing or double-counting reviewed evidence.
    Both registries are re-validated first, so a tampered or
    settled claim never classifies as a replay. Contract only: this
    grades and settles nothing, positions remain pending, and owner
    approval is still required for activation.
    """
    for registry in (existing, incoming):
        if not isinstance(
            registry, VoidProspectiveEvidenceManifestRegistryContract
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_REPLAY_INVALID_FAIL_CLOSED"
            )
    existing = replace(existing)
    incoming = replace(incoming)
    if existing.to_payload() == incoming.to_payload():
        return "IDEMPOTENT_REPLAY"
    if (
        set(existing.manifest_evidence_digests)
        & set(incoming.manifest_evidence_digests)
        or set(existing.prediction_row_ids)
        & set(incoming.prediction_row_ids)
        or set(existing.void_identity_ids)
        & set(incoming.void_identity_ids)
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_CONFLICT_FAIL_CLOSED"
        )
    return "DISTINCT_EVIDENCE"


def merge_void_prospective_evidence_manifest_registry_contracts(
    registries: Sequence[VoidProspectiveEvidenceManifestRegistryContract],
) -> VoidProspectiveEvidenceManifestRegistryContract:
    """Merge frozen shadow VOID registries into one registry (Phase 20).

    Owner review may accumulate registries pinned at different
    times (e.g. one per enumerated scope); merging them must follow
    the Phase 19 registry discipline instead of unioning blindly.
    Every registry is re-validated first. An exact re-submission of
    an already-merged registry is an idempotent replay: it adds no
    manifest or scope, and every manifest submission it recorded
    (``manifest_count + replayed_manifest_count``) is added to the
    merged ``replayed_manifest_count``, so merged
    ``manifest_count + replayed_manifest_count`` always equals the
    total manifest submissions across the inputs. A fully disjoint
    registry contributes its manifests, union scope, and totals.
    Anything overlapping but not identical -- a subset, superset,
    or different evidence over shared positions -- is rejected
    fail-closed by Phase 19 classification instead of silently
    replacing or double-counting reviewed evidence. Input order
    does not matter. Contract only: this grades and settles
    nothing, positions remain pending, ``void_grading_enabled``
    stays false, and owner approval is still required.
    """
    if isinstance(registries, (str, bytes)) or not isinstance(
        registries, Sequence
    ):
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_MERGE_INVALID_FAIL_CLOSED"
        )
    if not registries:
        raise RuntimeError(
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_MERGE_EMPTY_FAIL_CLOSED"
        )
    validated: list[VoidProspectiveEvidenceManifestRegistryContract] = []
    for registry in registries:
        if not isinstance(
            registry, VoidProspectiveEvidenceManifestRegistryContract
        ):
            raise RuntimeError(
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_MERGE_INVALID_FAIL_CLOSED"
            )
        validated.append(replace(registry))
    distinct: list[VoidProspectiveEvidenceManifestRegistryContract] = []
    replayed = 0
    for registry in validated:
        is_replay = False
        for existing in distinct:
            classification = (
                classify_void_prospective_evidence_manifest_registry_replay(
                    existing, registry
                )
            )
            if classification == "IDEMPOTENT_REPLAY":
                is_replay = True
                break
        if is_replay:
            replayed += (
                registry.manifest_count
                + registry.replayed_manifest_count
            )
        else:
            distinct.append(registry)
            replayed += registry.replayed_manifest_count
    fields: dict[str, Any] = {
        "manifest_evidence_digests": tuple(
            sorted(
                digest
                for item in distinct
                for digest in item.manifest_evidence_digests
            )
        ),
        "manifest_count": sum(
            item.manifest_count for item in distinct
        ),
        "replayed_manifest_count": replayed,
        "prediction_row_ids": tuple(
            sorted(
                row_id
                for item in distinct
                for row_id in item.prediction_row_ids
            )
        ),
        "void_identity_ids": tuple(
            sorted(
                identity_id
                for item in distinct
                for identity_id in item.void_identity_ids
            )
        ),
        "would_be_void_count": sum(
            item.would_be_void_count for item in distinct
        ),
        "total_stake_units": sum(
            (item.total_stake_units for item in distinct), Decimal("0")
        ),
        "total_returned_stake_units": sum(
            (item.total_returned_stake_units for item in distinct),
            Decimal("0"),
        ),
        "total_net_paper_units": sum(
            (item.total_net_paper_units for item in distinct),
            Decimal("0"),
        ),
        "total_paper_cost_units": sum(
            (item.total_paper_cost_units for item in distinct),
            Decimal("0"),
        ),
        "manifest_schema_version": (
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA
        ),
        "void_support": VOID_SUPPORT_NOT_SUPPORTED,
        "void_grading_enabled": False,
        "evaluation_mode": VOID_PROSPECTIVE_EVALUATION_MODE,
        "prospective_outcome": VOID_PROSPECTIVE_OUTCOME,
        "settlement_applied": False,
        "positions_remain_pending": True,
        "requires_owner_approval": True,
    }
    fields["registry_digest"] = _void_manifest_registry_digest(
        _void_manifest_registry_core_payload(fields)
    )
    return VoidProspectiveEvidenceManifestRegistryContract(**fields)


def load_normalized_result_input(path: str | Path) -> tuple[NormalizedResultRecord, ...]:
    """Load independent final-result observations from JSONL."""

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise RuntimeError("P43A_MISSING_RESULT_FAIL_CLOSED")
    try:
        rows = _read_jsonl_objects(resolved)
    except ValueError as exc:
        message = str(exc)
        if "contains no rows" in message or "is missing" in message:
            raise RuntimeError("P43A_MISSING_RESULT_FAIL_CLOSED") from exc
        raise
    if not rows:
        raise RuntimeError("P43A_MISSING_RESULT_FAIL_CLOSED")
    records: list[NormalizedResultRecord] = []
    seen: dict[str, NormalizedResultRecord] = {}
    for row in rows:
        record = parse_normalized_result_payload(row)
        existing = seen.get(record.prediction_row_id)
        if existing is not None:
            raise RuntimeError("P43A_CONFLICTING_RESULT_REJECTED")
        seen[record.prediction_row_id] = record
        records.append(record)
    return tuple(records)


def project_normalized_results(
    records: Sequence[NormalizedResultRecord],
) -> tuple[P40AOutcomeRow, ...]:
    return tuple(record.to_p40_outcome() for record in records)


def write_normalized_result_input(
    path: str | Path,
    records: Sequence[NormalizedResultRecord],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = _jsonl_bytes([record.to_payload() for record in records])
    if destination.exists() and destination.read_bytes() != content:
        raise RuntimeError(
            "P43A_CONFLICTING_EXISTING_ARTIFACT "
            f"{destination.name} already exists with a different payload"
        )
    if not destination.exists():
        destination.write_bytes(content)
    return destination


__all__ = (
    "FORBIDDEN_PREGAME_FIELD_NAMES",
    "NormalizedPregameInput",
    "NormalizedResultRecord",
    "NormalizedVoidAuthorityRecord",
    "P44A_PREGAME_INPUT_SCHEMA",
    "P44A_REPORT_RELATIVE_PATH",
    "P44A_RESULT_INPUT_SCHEMA",
    "P44A_VOID_AUTHORITY_INPUT_SCHEMA",
    "P44A_VOID_DISCLOSURE_SCHEMA",
    "P44A_VOID_GRADING_ECONOMICS_SCHEMA",
    "P44A_VOID_IDENTITY_IDEMPOTENCY_SCHEMA",
    "P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA",
    "P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA",
    "P44A_VOID_PROSPECTIVE_EVALUATION_SCHEMA",
    "P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA",
    "P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA",
    "TERMINAL_NON_PLAYED_STATUS",
    "VOID_CONFLICT_POLICY",
    "VOID_DISCLOSURE_CHANGE_POLICY",
    "VOID_PROSPECTIVE_EVALUATION_MODE",
    "VOID_PROSPECTIVE_OUTCOME",
    "VOID_REPLAY_POLICY",
    "VOID_SUPPORT_NOT_SUPPORTED",
    "VOID_TERMINAL_REASONS",
    "VoidDisclosureContract",
    "VoidGradingEconomicsContract",
    "VoidIdentityIdempotencyContract",
    "VoidProspectiveEvaluationContract",
    "VoidProspectiveEvidenceManifestContract",
    "VoidProspectiveEvidenceManifestRegistryContract",
    "VoidProspectiveEvaluationSummaryContract",
    "VoidProspectiveScopeCoverageContract",
    "build_void_disclosure_contract",
    "build_void_grading_economics_contract",
    "build_void_identity_idempotency_contract",
    "build_void_prospective_evaluation_contract",
    "build_void_prospective_evidence_manifest_contract",
    "build_void_prospective_evidence_manifest_registry_contract",
    "build_void_prospective_evaluation_summary_contract",
    "build_void_prospective_scope_coverage_contract",
    "classify_void_identity_replay",
    "classify_void_prospective_evidence_manifest_registry_replay",
    "classify_void_prospective_evidence_manifest_replay",
    "load_normalized_pregame_input",
    "load_normalized_result_input",
    "merge_void_prospective_evidence_manifest_registry_contracts",
    "parse_normalized_pregame_payload",
    "parse_normalized_result_payload",
    "parse_normalized_void_authority_payload",
    "parse_void_prospective_evidence_manifest_payload",
    "parse_void_prospective_evidence_manifest_registry_payload",
    "project_normalized_results",
    "reject_pregame_outcome_fields",
    "write_normalized_pregame_input",
    "write_normalized_result_input",
)
