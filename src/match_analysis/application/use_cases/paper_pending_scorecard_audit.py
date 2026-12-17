"""Read-only pending inventory, fail-closed reason and scorecard audit.

Covers D2+D3+F2 over committed ``moneyline_paper_decision_v1`` paper
states without settling, grading, or expanding the execution surface:

- D2: pending paper positions (opened, not settled) counted and
  classified, with frozen-odds best/worst-case net exposure.  Decision
  rows whose prediction has no evaluation yet are inventoried alongside.
  Nothing here settles a position.
- D3: every decision reason must belong to the canonical registry
  (``NO_BET_REASON_CODES`` plus the BET reason); an unknown reason, an
  orphan/duplicate settlement, or a VOID settlement is an error, never
  silently dropped.  VOID settlement stays unsupported.
- F2: scorecard and paper-cost breakdown recomputed from the frozen
  odds/cost on each settlement (gross PnL, paper cost, net), plus exact
  recomputation of stored ``estimated_net_ev`` and Brier components from
  the frozen probability/odds.  Mismatches are reported, not hidden.

Every percentage/ratio carries its denominator; zero denominators report
``NOT_ENOUGH_DATA`` instead of a fabricated value.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from .moneyline_paper_decision import BET_REASON_CODE, NO_BET_REASON_CODES

AUDIT_SCHEMA = "moneyline_paper_decision_v1.pending_failclosed_scorecard_audit.v1"

_COLLECTIONS = ("decisions", "positions", "settlements", "prediction_evaluations")
_PENDING_COHORT_FIELDS = ("game_type", "data_mode", "selection", "model_domain_status")
_SCORECARD_COHORT_FIELDS = ("game_type", "data_mode", "selection")


def _decimal(value: Any, *, label: str, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label}: {field} must be a finite decimal")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {field} must be a finite decimal") from exc
    if not parsed.is_finite():
        raise ValueError(f"{label}: {field} must be a finite decimal")
    return parsed


def _decimal_text(value: Decimal) -> str:
    normalized = format(value.normalize(), "f")
    return "0" if normalized in ("-0", "") else normalized


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    percent = None
    if denominator:
        percent = str(
            (Decimal(numerator) * Decimal(100) / Decimal(denominator)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
    return {
        "numerator": numerator,
        "denominator": denominator,
        "percent": percent,
        "status": "AVAILABLE" if denominator else "NOT_ENOUGH_DATA",
    }


def _rows(state: Mapping[str, Any], label: str, name: str) -> list[Mapping[str, Any]]:
    rows = state.get(name)
    if not isinstance(rows, list):
        raise ValueError(f"{label}: {name} must be a list")
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{label}: {name} row must be an object")
    return rows


def _position_economics(row: Mapping[str, Any], *, label: str) -> tuple[Decimal, Decimal, Decimal]:
    odds = _decimal(row.get("decimal_odds"), label=label, field="decimal_odds")
    cost = _decimal(row.get("paper_cost_per_unit"), label=label, field="paper_cost_per_unit")
    stake = _decimal(row.get("stake_units"), label=label, field="stake_units")
    if odds <= 1:
        raise ValueError(f"{label}: decimal_odds must exceed 1")
    if cost < 0:
        raise ValueError(f"{label}: paper_cost_per_unit must be non-negative")
    if stake <= 0:
        raise ValueError(f"{label}: stake_units must be positive")
    return odds, cost, stake


def _scorecard(settlements: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    wins = sum(1 for _, row in settlements if row["status"] == "WIN")
    losses = len(settlements) - wins
    gross = Decimal("0")
    cost_total = Decimal("0")
    stored_net = Decimal("0")
    stake_total = Decimal("0")
    mismatches: list[dict[str, Any]] = []
    for label, row in settlements:
        odds, cost, stake = _position_economics(row, label=label)
        row_gross = stake * (odds - 1) if row["status"] == "WIN" else -stake
        row_cost = stake * cost
        recomputed = row_gross - row_cost
        stored = _decimal(row.get("net_paper_units"), label=label, field="net_paper_units")
        gross += row_gross
        cost_total += row_cost
        stored_net += stored
        stake_total += stake
        if stored != recomputed:
            mismatches.append(
                {
                    "state": label,
                    "position_id": row.get("position_id"),
                    "status": row["status"],
                    "stored_net_paper_units": _decimal_text(stored),
                    "recomputed_net_paper_units": _decimal_text(recomputed),
                }
            )
    net = gross - cost_total
    return {
        "settled": len(settlements),
        "win": wins,
        "loss": losses,
        "win_rate": _ratio(wins, len(settlements)),
        "settled_stake_units": _decimal_text(stake_total),
        "gross_paper_pnl_before_cost": _decimal_text(gross),
        "paper_cost_total": _decimal_text(cost_total),
        "net_paper_pnl_recomputed_from_frozen_odds": _decimal_text(net),
        "net_paper_pnl_stored": _decimal_text(stored_net),
        "stored_matches_recomputed": not mismatches,
        "net_mismatches": mismatches,
        "paper_roi_on_settled_stake": {
            "value": _decimal_text(net / stake_total) if stake_total else None,
            "denominator_stake_units": _decimal_text(stake_total),
            "status": "AVAILABLE" if stake_total else "NOT_ENOUGH_DATA",
        },
    }


def audit_paper_pending_scorecard(
    states: Sequence[Mapping[str, Any]],
    *,
    state_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit paper states read-only; raise ValueError on malformed rows."""
    labels = (
        list(state_labels)
        if state_labels is not None
        else [f"state_{index}" for index in range(len(states))]
    )
    if len(labels) != len(states):
        raise ValueError("state_labels must match states in length")

    decisions: list[tuple[str, Mapping[str, Any]]] = []
    positions: list[tuple[str, Mapping[str, Any]]] = []
    settlements: list[tuple[str, Mapping[str, Any]]] = []
    evaluations: list[tuple[str, Mapping[str, Any]]] = []
    pending: list[tuple[str, Mapping[str, Any]]] = []
    per_state: list[dict[str, Any]] = []

    for label, state in zip(labels, states):
        state_rows = {name: _rows(state, label, name) for name in _COLLECTIONS}
        for row in state_rows["decisions"]:
            decision, reason = row.get("decision"), row.get("reason_code")
            if decision == "BET" and reason != BET_REASON_CODE:
                raise ValueError(f"{label}: BET with unknown reason_code {reason!r}")
            if decision == "NO_BET" and reason not in NO_BET_REASON_CODES:
                raise ValueError(f"{label}: NO_BET with unknown reason_code {reason!r}")
            if decision not in ("BET", "NO_BET"):
                raise ValueError(f"{label}: unknown decision value {decision!r}")
        position_ids = [str(row.get("position_id")) for row in state_rows["positions"]]
        if len(position_ids) != len(set(position_ids)) or "None" in position_ids:
            raise ValueError(f"{label}: duplicate or missing position_id")
        settled_ids: list[str] = []
        for row in state_rows["settlements"]:
            if row.get("status") == "VOID":
                raise ValueError(
                    f"{label}: VOID settlement present but VOID is not supported"
                )
            if row.get("status") not in ("WIN", "LOSS"):
                raise ValueError(f"{label}: unknown settlement status {row.get('status')!r}")
            settled_ids.append(str(row.get("position_id")))
        if len(settled_ids) != len(set(settled_ids)):
            raise ValueError(f"{label}: duplicate settlement for one position")
        orphans = sorted(set(settled_ids) - set(position_ids))
        if orphans:
            raise ValueError(f"{label}: settlement without position {orphans}")

        state_pending = [
            row
            for row in state_rows["positions"]
            if str(row.get("position_id")) not in set(settled_ids)
        ]
        evaluated = {
            (row.get("prediction_run_id"), row.get("prediction_fingerprint"))
            for row in state_rows["prediction_evaluations"]
        }
        unevaluated = [
            row
            for row in state_rows["decisions"]
            if isinstance(row.get("decision_identity"), Mapping)
            and (
                row["decision_identity"].get("prediction_run_id"),
                row["decision_identity"].get("prediction_fingerprint"),
            )
            not in evaluated
        ]
        per_state.append(
            {
                "state": label,
                "decisions": len(state_rows["decisions"]),
                "positions": len(state_rows["positions"]),
                "settlements": len(state_rows["settlements"]),
                "pending_positions": _ratio(
                    len(state_pending), len(state_rows["positions"])
                ),
                "unevaluated_decision_rows": _ratio(
                    len(unevaluated), len(state_rows["decisions"])
                ),
            }
        )
        decisions.extend((label, row) for row in state_rows["decisions"])
        positions.extend((label, row) for row in state_rows["positions"])
        settlements.extend((label, row) for row in state_rows["settlements"])
        evaluations.extend((label, row) for row in state_rows["prediction_evaluations"])
        pending.extend((label, row) for row in state_pending)

    # D2 pending classification and frozen-odds exposure (no settlement).
    pending_stake = Decimal("0")
    pending_cost = Decimal("0")
    best_case = Decimal("0")
    worst_case = Decimal("0")
    for label, row in pending:
        odds, cost, stake = _position_economics(row, label=label)
        pending_stake += stake
        pending_cost += stake * cost
        best_case += stake * (odds - 1 - cost)
        worst_case += -stake * (1 + cost)
    pending_cohorts = {
        field: dict(
            sorted(Counter(str(row.get(field)) for _, row in pending).items())
        )
        for field in _PENDING_COHORT_FIELDS
    }

    # D3 reason registry coverage over the audited states.
    observed = Counter(str(row["reason_code"]) for _, row in decisions)
    observed_no_bet = sorted(code for code in observed if code in NO_BET_REASON_CODES)

    # F2 exact recomputation of stored EV and Brier from frozen inputs.
    ev_checked = ev_matched = 0
    ev_not_recomputable = 0
    ev_mismatches: list[dict[str, Any]] = []
    for label, row in decisions:
        policy = row.get("policy_parameters")
        cost_value = policy.get("paper_cost_per_unit") if isinstance(policy, Mapping) else None
        inputs = (row.get("probability"), row.get("decimal_odds"), cost_value)
        if row.get("estimated_net_ev") is None or any(value is None for value in inputs):
            ev_not_recomputable += 1
            continue
        probability = _decimal(inputs[0], label=label, field="probability")
        odds = _decimal(inputs[1], label=label, field="decimal_odds")
        cost = _decimal(inputs[2], label=label, field="paper_cost_per_unit")
        stored = _decimal(row["estimated_net_ev"], label=label, field="estimated_net_ev")
        ev_checked += 1
        if probability * odds - 1 - cost == stored:
            ev_matched += 1
        else:
            ev_mismatches.append(
                {
                    "state": label,
                    "decision_id": row.get("decision_id"),
                    "stored_estimated_net_ev": _decimal_text(stored),
                    "recomputed_estimated_net_ev": _decimal_text(
                        probability * odds - 1 - cost
                    ),
                }
            )

    brier_checked = brier_matched = 0
    brier_excluded = 0
    brier_mismatches: list[dict[str, Any]] = []
    brier_sum = Decimal("0")
    for label, row in evaluations:
        if row.get("status") != "AVAILABLE" or row.get("brier_component") is None:
            brier_excluded += 1
            continue
        if row.get("selection") not in ("HOME", "AWAY") or row.get(
            "actual_winner"
        ) not in ("HOME", "AWAY"):
            raise ValueError(f"{label}: evaluation selection/actual_winner invalid")
        probability = _decimal(row.get("probability"), label=label, field="probability")
        stored = _decimal(row["brier_component"], label=label, field="brier_component")
        target = Decimal(1) if row["selection"] == row["actual_winner"] else Decimal(0)
        recomputed = (probability - target) ** 2
        brier_checked += 1
        brier_sum += stored
        if recomputed == stored:
            brier_matched += 1
        else:
            brier_mismatches.append(
                {
                    "state": label,
                    "evaluation_id": row.get("evaluation_id"),
                    "stored_brier_component": _decimal_text(stored),
                    "recomputed_brier_component": _decimal_text(recomputed),
                }
            )

    scorecard = _scorecard(settlements)
    scorecard_cohorts = {}
    for field in _SCORECARD_COHORT_FIELDS:
        groups: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
        for item in settlements:
            groups.setdefault(str(item[1].get(field)), []).append(item)
        scorecard_cohorts[field] = {
            key: _scorecard(groups[key]) for key in sorted(groups)
        }

    return {
        "schema_version": AUDIT_SCHEMA,
        "paper_only": True,
        "not_a_real_fill": True,
        "settlement_applied_by_audit": False,
        "void_support": "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT",
        "states": labels,
        "per_state": per_state,
        "pending_inventory": {
            "pending_positions": _ratio(len(pending), len(positions)),
            "settled_positions": _ratio(len(settlements), len(positions)),
            "classification": pending_cohorts,
            "pending_stake_units": _decimal_text(pending_stake),
            "pending_paper_cost_exposure": _decimal_text(pending_cost),
            "best_case_net_if_all_pending_win": _decimal_text(best_case),
            "worst_case_net_if_all_pending_lose": _decimal_text(worst_case),
            "unevaluated_decision_rows": _ratio(
                sum(item["unevaluated_decision_rows"]["numerator"] for item in per_state),
                len(decisions),
            ),
        },
        "fail_closed_reason_coverage": {
            "registry_size": len(NO_BET_REASON_CODES),
            "bet_reason_code": BET_REASON_CODE,
            "observed_reason_counts": dict(sorted(observed.items())),
            "observed_no_bet_reasons": observed_no_bet,
            "unobserved_no_bet_reasons": [
                code for code in NO_BET_REASON_CODES if code not in observed
            ],
            "observed_coverage": _ratio(len(observed_no_bet), len(NO_BET_REASON_CODES)),
            "unknown_reasons_rejected": True,
        },
        "scorecard": scorecard,
        "scorecard_cohorts": scorecard_cohorts,
        "frozen_odds_recomputation": {
            "estimated_net_ev": {
                "checked": ev_checked,
                "matched": ev_matched,
                "not_recomputable": ev_not_recomputable,
                "denominator_decisions": len(decisions),
                "mismatches": ev_mismatches,
            },
            "brier_component": {
                "checked": brier_checked,
                "matched": brier_matched,
                "excluded_not_available": brier_excluded,
                "denominator_evaluations": len(evaluations),
                "mean_brier": {
                    "value": (
                        _decimal_text(brier_sum / Decimal(brier_checked))
                        if brier_checked
                        else None
                    ),
                    "denominator": brier_checked,
                    "status": "AVAILABLE" if brier_checked else "NOT_ENOUGH_DATA",
                },
                "mismatches": brier_mismatches,
            },
        },
    }


__all__ = ["AUDIT_SCHEMA", "audit_paper_pending_scorecard"]
