"""Read-only BET/NO_BET distribution and quote-provenance audit (F1+F3).

Audits committed ``moneyline_paper_decision_v1`` paper states without
settling, grading, or otherwise expanding the execution surface.  VOID
settlement stays unsupported: this module only counts decision rows and
checks whether the quote provenance frozen with each decision is complete.

Every percentage carries its denominator.  The headline denominator is
decision rows (not unique games); unique candidate games are reported
alongside so duplicated decisions for one game cannot silently inflate
the sample.  Provenance completeness is reported three ways -- over all
decisions, over decisions that carry a quote snapshot, and over BET
decisions -- because a NO_BET recorded before any quote existed is
missing provenance by construction, not by data loss.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

AUDIT_SCHEMA = "moneyline_paper_decision_v1.distribution_provenance_audit.v1"

DECISION_BET = "BET"
DECISION_NO_BET = "NO_BET"

# Fields frozen by moneyline_paper_decision._snapshot_projection.  A quote
# snapshot missing any of them cannot be traced back to its source row.
REQUIRED_QUOTE_PROVENANCE_FIELDS = (
    "snapshot_identity",
    "source",
    "source_identity",
    "market",
    "market_code",
    "observed_at_utc",
    "game_identity",
    "home_decimal_odds",
    "away_decimal_odds",
)

_COHORT_FIELDS = ("game_type", "data_mode", "model_domain_status", "selection")


def _percent(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    value = (Decimal(numerator) * Decimal(100) / Decimal(denominator)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return str(value)


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "percent": _percent(numerator, denominator),
        "status": "AVAILABLE" if denominator else "NOT_ENOUGH_DATA",
    }


def _field_present(quote: Mapping[str, Any], field: str) -> bool:
    value = quote.get(field)
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None


def _missing_provenance_fields(decision: Mapping[str, Any]) -> list[str]:
    quote = decision.get("quote_snapshot")
    if not isinstance(quote, Mapping):
        return list(REQUIRED_QUOTE_PROVENANCE_FIELDS)
    return [
        field
        for field in REQUIRED_QUOTE_PROVENANCE_FIELDS
        if not _field_present(quote, field)
    ]


def _distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    denominator = len(rows)
    bet = sum(1 for row in rows if row["decision"] == DECISION_BET)
    no_bet = denominator - bet
    return {
        "denominator": denominator,
        "bet": _ratio(bet, denominator),
        "no_bet": _ratio(no_bet, denominator),
        "reason_counts": dict(
            sorted(Counter(str(row.get("reason_code")) for row in rows).items())
        ),
    }


def audit_paper_decision_states(
    states: Sequence[Mapping[str, Any]],
    *,
    state_labels: Sequence[str] | None = None,
    missing_sample_limit: int = 5,
) -> dict[str, Any]:
    """Audit paper states; raise ValueError on malformed decision rows.

    Fail-closed: an unknown decision value or a state without a decisions
    list is an error, never silently dropped from the denominator.
    """
    if missing_sample_limit < 0:
        raise ValueError("missing_sample_limit must be >= 0")
    labels = (
        list(state_labels)
        if state_labels is not None
        else [f"state_{index}" for index in range(len(states))]
    )
    if len(labels) != len(states):
        raise ValueError("state_labels must match states in length")

    labelled_rows: list[tuple[str, Mapping[str, Any]]] = []
    per_state: list[dict[str, Any]] = []
    for label, state in zip(labels, states):
        decisions = state.get("decisions")
        if not isinstance(decisions, list):
            raise ValueError(f"{label}: decisions must be a list")
        rows: list[Mapping[str, Any]] = []
        for row in decisions:
            if not isinstance(row, Mapping):
                raise ValueError(f"{label}: decision row must be an object")
            if row.get("decision") not in (DECISION_BET, DECISION_NO_BET):
                raise ValueError(
                    f"{label}: unknown decision value {row.get('decision')!r}"
                )
            rows.append(row)
            labelled_rows.append((label, row))
        per_state.append({"state": label, **_distribution(rows)})

    rows = [row for _, row in labelled_rows]
    timestamps = sorted(
        str(row["decision_at_utc"]) for row in rows if row.get("decision_at_utc")
    )
    game_pks = {
        (row.get("decision_identity") or {}).get("game_pk")
        for row in rows
        if isinstance(row.get("decision_identity"), Mapping)
    }
    game_pks.discard(None)

    cohorts: dict[str, dict[str, Any]] = {}
    for field in _COHORT_FIELDS:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            groups.setdefault(str(row.get(field)), []).append(row)
        cohorts[field] = {
            key: _distribution(groups[key]) for key in sorted(groups)
        }

    missing_by_row = [
        (label, row, _missing_provenance_fields(row))
        for label, row in labelled_rows
    ]
    complete = [item for item in missing_by_row if not item[2]]
    with_quote = [
        item for item in missing_by_row if isinstance(item[1].get("quote_snapshot"), Mapping)
    ]
    bet_rows = [item for item in missing_by_row if item[1]["decision"] == DECISION_BET]
    field_completeness = {
        field: _ratio(
            sum(
                1
                for _, row in labelled_rows
                if isinstance(row.get("quote_snapshot"), Mapping)
                and _field_present(row["quote_snapshot"], field)
            ),
            len(rows),
        )
        for field in REQUIRED_QUOTE_PROVENANCE_FIELDS
    }
    missing_samples = [
        {
            "state": label,
            "decision_id": row.get("decision_id"),
            "decision": row["decision"],
            "reason_code": row.get("reason_code"),
            "quote_snapshot_present": isinstance(row.get("quote_snapshot"), Mapping),
            "missing_fields": missing,
        }
        for label, row, missing in missing_by_row
        if missing
    ][:missing_sample_limit]

    return {
        "schema_version": AUDIT_SCHEMA,
        "paper_only": True,
        "not_a_real_fill": True,
        "void_support": "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT",
        "denominator_basis": "decision rows (not unique games)",
        "states": labels,
        "period": {
            "first_decision_at_utc": timestamps[0] if timestamps else None,
            "last_decision_at_utc": timestamps[-1] if timestamps else None,
            "decisions_with_timestamp": _ratio(len(timestamps), len(rows)),
        },
        "unique_candidate_games": {
            "value": len(game_pks),
            "denominator": len(rows),
        },
        "distribution": _distribution(rows),
        "per_state": per_state,
        "cohorts": cohorts,
        "quote_provenance": {
            "required_fields": list(REQUIRED_QUOTE_PROVENANCE_FIELDS),
            "complete_all_decisions": _ratio(len(complete), len(rows)),
            "complete_with_quote_snapshot": _ratio(
                sum(1 for item in with_quote if not item[2]), len(with_quote)
            ),
            "complete_bet_decisions": _ratio(
                sum(1 for item in bet_rows if not item[2]), len(bet_rows)
            ),
            "field_completeness_all_decisions": field_completeness,
            "incomplete_decisions": len(rows) - len(complete),
            "missing_samples": missing_samples,
            "missing_sample_limit": missing_sample_limit,
        },
    }


__all__ = [
    "AUDIT_SCHEMA",
    "REQUIRED_QUOTE_PROVENANCE_FIELDS",
    "audit_paper_decision_states",
]
