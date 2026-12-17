from __future__ import annotations

import copy
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from match_analysis.application.use_cases.moneyline_paper_decision import (
    DATA_MODE_FIXTURE,
    DATA_MODE_PROSPECTIVE,
    NO_BET_REASON_CODES,
    FrozenPredictionRun,
    PaperPolicyConfig,
    run_moneyline_paper_decision,
)
from match_analysis.application.use_cases.paper_pending_scorecard_audit import (
    audit_paper_pending_scorecard,
)
from tests.unit.test_moneyline_paper_decision import (
    DECISION_AT,
    SETTLED_AT,
    _prediction,
    _quote,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_STATES = (
    "report/moneyline_paper_decision_v1/paper_state.json",
    "report/moneyline_paper_decision_v1/p52a_f_identity_fix_v1/paper_state.json",
)
CONFIG = PaperPolicyConfig(Decimal("0.05"), 600, Decimal("0.02"))


def _run_case(root: Path, name: str, *, prediction, quotes, **overrides):
    run = FrozenPredictionRun(
        run_id="fixture-run-1",
        run_classification="HISTORICAL_REHEARSAL",
        run_dir=root,
        predictions=(prediction,),
        game_type="R",
    )
    return run_moneyline_paper_decision(
        run=run,
        quote_snapshots=quotes,
        output_dir=root / name,
        config=overrides.pop("config", CONFIG),
        decision_at_utc=overrides.pop("decision_at_utc", DECISION_AT),
        settled_at_utc=SETTLED_AT,
        data_mode=overrides.pop("data_mode", DATA_MODE_FIXTURE),
        **overrides,
    )


def _mutated_prediction(mutator):
    prediction = copy.deepcopy(_prediction(101))
    mutator(prediction)
    return prediction


def _mutated_quote(prediction, mutator):
    quote = copy.deepcopy(_quote(prediction))
    mutator(quote)
    return quote


class NoBetReasonCoverageTest(unittest.TestCase):
    """D3: every registry reason is actually triggered, table-driven."""

    def test_every_no_bet_reason_is_triggered_fail_closed(self) -> None:
        base = _prediction(101)
        cases = {
            "CONFIG_MISSING": dict(
                prediction=base, quotes=[_quote(base)], config=PaperPolicyConfig()
            ),
            "PREDICTION_AUTHORITY_MISSING": dict(
                prediction=_mutated_prediction(
                    lambda p: p["model_identity"].update(model_id="")
                ),
                quotes=[_quote(base)],
            ),
            "PREDICTION_SELECTION_INVALID": dict(
                prediction=_mutated_prediction(
                    lambda p: p["model_identity"].update(selection="DRAW")
                ),
                quotes=[_quote(base)],
            ),
            "PREDICTION_PROBABILITY_INVALID": dict(
                prediction=_mutated_prediction(
                    lambda p: p["model_identity"].update(p_home="1.2", p_away="-0.2")
                ),
                quotes=[_quote(base)],
            ),
            "PREDICTION_MARKET_MISMATCH": dict(
                prediction=_mutated_prediction(
                    lambda p: p["model_identity"].update(
                        model_probability_source="run_line_probability"
                    )
                ),
                quotes=[_quote(base)],
            ),
            "PREDICTION_IDENTITY_INVALID": dict(
                prediction=_mutated_prediction(
                    lambda p: p["game_identity"].update(home_team_code="HOME")
                ),
                quotes=[_quote(base)],
            ),
            "PREDICTION_TIME_INVALID": dict(
                prediction=_mutated_prediction(
                    lambda p: p["game_identity"].update(scheduled_start_utc="not-a-time")
                ),
                quotes=[_quote(base)],
            ),
            "GAME_ALREADY_STARTED": dict(
                prediction=base,
                quotes=[_quote(base)],
                decision_at_utc="2026-08-01T19:00:00Z",
            ),
            "PREDICTION_NOT_PREEXISTING": dict(
                prediction=_mutated_prediction(
                    lambda p: p["prediction_authority"].update(created_at_utc=DECISION_AT)
                ),
                quotes=[_quote(base)],
            ),
            "ODDS_SOURCE_NOT_CONFIGURED": dict(prediction=base, quotes=None),
            "ODDS_SOURCE_UNAVAILABLE": dict(
                prediction=base,
                quotes=None,
                quote_missing_reason="ODDS_SOURCE_UNAVAILABLE",
            ),
            "QUOTE_MISSING": dict(
                prediction=base, quotes=[], quote_missing_reason="QUOTE_MISSING"
            ),
            "QUOTE_AMBIGUOUS": dict(
                prediction=base,
                quotes=[
                    _quote(base),
                    _mutated_quote(
                        base, lambda q: q.update(snapshot_identity="fixture-quote-101-two")
                    ),
                ],
            ),
            "QUOTE_OFFICIAL_CROSSWALK_AMBIGUOUS": dict(
                prediction=base,
                quotes=None,
                quote_issues_by_game_pk={101: "QUOTE_OFFICIAL_CROSSWALK_AMBIGUOUS"},
            ),
            "QUOTE_PROVENANCE_MISSING": dict(
                prediction=base,
                quotes=[_mutated_quote(base, lambda q: q.update(source_identity={}))],
            ),
            "FIXTURE_QUOTE_NOT_PROSPECTIVE": dict(
                prediction=base, quotes=[_quote(base)], data_mode=DATA_MODE_PROSPECTIVE
            ),
            "QUOTE_MARKET_MISMATCH": dict(
                prediction=base,
                quotes=[_mutated_quote(base, lambda q: q.update(market="SPREAD"))],
            ),
            "QUOTE_IDENTITY_MISMATCH": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(
                        base,
                        lambda q: q["game_identity"].update(provider_game_id="999"),
                    )
                ],
            ),
            "QUOTE_TIMESTAMP_INVALID": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(base, lambda q: q.update(observed_at_utc="garbage"))
                ],
            ),
            # Observed at game start: also after the decision, so this only
            # fires if NOT_PREGAME is checked before FROM_FUTURE.
            "QUOTE_NOT_PREGAME": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(
                        base,
                        lambda q: q.update(observed_at_utc="2026-08-01T19:00:00Z"),
                    )
                ],
            ),
            "QUOTE_FROM_FUTURE": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(
                        base,
                        lambda q: q.update(observed_at_utc="2026-08-01T18:00:01Z"),
                    )
                ],
            ),
            "QUOTE_EXPIRED": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(
                        base,
                        lambda q: q.update(observed_at_utc="2026-08-01T17:30:00Z"),
                    )
                ],
            ),
            "QUOTE_ODDS_INVALID": dict(
                prediction=base,
                quotes=[
                    _mutated_quote(base, lambda q: q.update(home_decimal_odds="1.00"))
                ],
            ),
            "EV_BELOW_MIN_NET_EV": dict(
                prediction=base,
                quotes=[_quote(base)],
                config=PaperPolicyConfig(Decimal("0.19"), 600, Decimal("0.02")),
            ),
        }
        # POSITION_ALREADY_EXISTS needs a pre-existing position (below);
        # together the table must cover the whole registry, no more, no less.
        self.assertEqual(
            set(cases) | {"POSITION_ALREADY_EXISTS"}, set(NO_BET_REASON_CODES)
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for reason, kwargs in cases.items():
                with self.subTest(reason=reason):
                    state = _run_case(root, reason.lower(), **kwargs)
                    self.assertEqual(len(state["decisions"]), 1)
                    self.assertEqual(state["decisions"][0]["decision"], "NO_BET")
                    self.assertEqual(state["decisions"][0]["reason_code"], reason)
                    self.assertEqual(state["positions"], [])

            # Unparseable odds fail closed the same way as odds <= 1.
            state = _run_case(
                root,
                "odds-garbage",
                prediction=base,
                quotes=[
                    _mutated_quote(base, lambda q: q.update(home_decimal_odds="garbage"))
                ],
            )
            self.assertEqual(state["decisions"][0]["reason_code"], "QUOTE_ODDS_INVALID")

            first = _run_case(root, "already-exists", prediction=base, quotes=[_quote(base)])
            self.assertEqual(first["decisions"][0]["decision"], "BET")
            updated_quote = _mutated_quote(
                base,
                lambda q: q.update(
                    snapshot_identity="fixture-quote-101-updated",
                    observed_at_utc="2026-08-01T18:04:30Z",
                ),
            )
            second = _run_case(
                root,
                "already-exists",
                prediction=base,
                quotes=[updated_quote],
                decision_at_utc="2026-08-01T18:05:00Z",
            )
            self.assertIn(
                "POSITION_ALREADY_EXISTS",
                {row["reason_code"] for row in second["decisions"]},
            )
            self.assertEqual(len(second["positions"]), 1)

    def test_unknown_caller_supplied_reason_is_rejected_before_writing(self) -> None:
        base = _prediction(101)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for kwargs in (
                dict(quote_missing_reason="BOGUS_REASON"),
                dict(quote_issues_by_game_pk={101: "BOGUS_REASON"}),
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaisesRegex(ValueError, "unknown NO_BET reason_code"):
                        _run_case(root, "bogus", prediction=base, quotes=None, **kwargs)
                    self.assertFalse((root / "bogus" / "paper_state.json").exists())


def _decision(decision="NO_BET", reason="EV_BELOW_MIN_NET_EV", **overrides):
    row = {
        "decision_id": "dec-1",
        "decision": decision,
        "reason_code": reason,
        "decision_identity": {
            "prediction_run_id": "run-1",
            "prediction_fingerprint": "fp-1",
            "game_pk": 1,
        },
        "probability": "0.75",
        "decimal_odds": "1.6",
        "estimated_net_ev": "0.18",
        "policy_parameters": {"paper_cost_per_unit": "0.02"},
    }
    row.update(overrides)
    return row


def _position(position_id, **overrides):
    row = {
        "position_id": position_id,
        "game_type": "R",
        "data_mode": "FIXTURE",
        "selection": "HOME",
        "model_domain_status": "REGULAR_SEASON",
        "decimal_odds": "1.8",
        "paper_cost_per_unit": "0.02",
        "stake_units": "1",
    }
    row.update(overrides)
    return row


def _settlement(position_id, status, **overrides):
    row = {
        "position_id": position_id,
        "status": status,
        "game_type": "R",
        "data_mode": "FIXTURE",
        "selection": "HOME",
        "decimal_odds": "1.6",
        "paper_cost_per_unit": "0.02",
        "stake_units": "1",
        "net_paper_units": "0.58",
    }
    row.update(overrides)
    return row


def _state(**overrides):
    state = {
        "decisions": [_decision()],
        "positions": [],
        "settlements": [],
        "prediction_evaluations": [],
    }
    state.update(overrides)
    return state


class PendingScorecardAuditTest(unittest.TestCase):
    def test_pending_inventory_and_scorecard_cost_breakdown(self) -> None:
        state = _state(
            decisions=[
                _decision("BET", "EV_THRESHOLD_MET", decision_id="bet-1"),
                _decision(decision_id="no-bet-1"),
            ],
            positions=[
                _position("win-1", decimal_odds="1.6"),
                _position("loss-1", selection="AWAY", decimal_odds="2.3"),
                _position("pending-1"),
                _position(
                    "pending-2",
                    game_type="F",
                    data_mode="PROSPECTIVE",
                    selection="AWAY",
                    model_domain_status="POSTSEASON_OR_NON_R_DIAGNOSTIC",
                    decimal_odds="2",
                    paper_cost_per_unit="0.05",
                ),
            ],
            settlements=[
                _settlement("win-1", "WIN"),
                _settlement(
                    "loss-1",
                    "LOSS",
                    selection="AWAY",
                    decimal_odds="2.3",
                    net_paper_units="-1.02",
                ),
            ],
            prediction_evaluations=[
                {
                    "evaluation_id": "eval-1",
                    "prediction_run_id": "run-1",
                    "prediction_fingerprint": "fp-1",
                    "selection": "HOME",
                    "actual_winner": "HOME",
                    "probability": "0.75",
                    "brier_component": "0.0625",
                    "status": "AVAILABLE",
                },
                {
                    "evaluation_id": "eval-2",
                    "status": "INVALID_PROBABILITY",
                    "brier_component": None,
                },
            ],
        )
        audit = audit_paper_pending_scorecard([state], state_labels=["s1"])

        pending = audit["pending_inventory"]
        self.assertEqual(
            pending["pending_positions"],
            {"numerator": 2, "denominator": 4, "percent": "50.00", "status": "AVAILABLE"},
        )
        self.assertEqual(pending["classification"]["game_type"], {"F": 1, "R": 1})
        self.assertEqual(pending["classification"]["selection"], {"AWAY": 1, "HOME": 1})
        self.assertEqual(pending["pending_stake_units"], "2")
        self.assertEqual(pending["pending_paper_cost_exposure"], "0.07")
        self.assertEqual(pending["best_case_net_if_all_pending_win"], "1.73")
        self.assertEqual(pending["worst_case_net_if_all_pending_lose"], "-2.07")
        self.assertFalse(audit["settlement_applied_by_audit"])

        scorecard = audit["scorecard"]
        self.assertEqual((scorecard["win"], scorecard["loss"]), (1, 1))
        self.assertEqual(scorecard["win_rate"]["percent"], "50.00")
        self.assertEqual(scorecard["gross_paper_pnl_before_cost"], "-0.4")
        self.assertEqual(scorecard["paper_cost_total"], "0.04")
        self.assertEqual(scorecard["net_paper_pnl_recomputed_from_frozen_odds"], "-0.44")
        self.assertEqual(scorecard["net_paper_pnl_stored"], "-0.44")
        self.assertTrue(scorecard["stored_matches_recomputed"])
        self.assertEqual(scorecard["paper_roi_on_settled_stake"]["value"], "-0.22")
        self.assertEqual(
            audit["scorecard_cohorts"]["selection"]["AWAY"]["net_paper_pnl_stored"],
            "-1.02",
        )

        recomputation = audit["frozen_odds_recomputation"]
        self.assertEqual(recomputation["estimated_net_ev"]["checked"], 2)
        self.assertEqual(recomputation["estimated_net_ev"]["matched"], 2)
        self.assertEqual(recomputation["brier_component"]["checked"], 1)
        self.assertEqual(recomputation["brier_component"]["matched"], 1)
        self.assertEqual(recomputation["brier_component"]["excluded_not_available"], 1)
        self.assertEqual(recomputation["brier_component"]["mean_brier"]["value"], "0.0625")

        coverage = audit["fail_closed_reason_coverage"]
        self.assertEqual(coverage["registry_size"], len(NO_BET_REASON_CODES))
        self.assertEqual(
            coverage["observed_reason_counts"],
            {"EV_BELOW_MIN_NET_EV": 1, "EV_THRESHOLD_MET": 1},
        )
        self.assertEqual(coverage["observed_coverage"]["numerator"], 1)

    def test_stored_values_that_disagree_with_frozen_odds_are_reported(self) -> None:
        state = _state(
            decisions=[_decision(estimated_net_ev="0.99")],
            positions=[_position("win-1", decimal_odds="1.6")],
            settlements=[_settlement("win-1", "WIN", net_paper_units="9.99")],
            prediction_evaluations=[
                {
                    "evaluation_id": "eval-1",
                    "selection": "HOME",
                    "actual_winner": "AWAY",
                    "probability": "0.75",
                    "brier_component": "0.01",
                    "status": "AVAILABLE",
                }
            ],
        )
        audit = audit_paper_pending_scorecard([state])
        self.assertFalse(audit["scorecard"]["stored_matches_recomputed"])
        self.assertEqual(
            audit["scorecard"]["net_mismatches"][0]["recomputed_net_paper_units"], "0.58"
        )
        ev = audit["frozen_odds_recomputation"]["estimated_net_ev"]
        self.assertEqual((ev["checked"], ev["matched"]), (1, 0))
        self.assertEqual(ev["mismatches"][0]["recomputed_estimated_net_ev"], "0.18")
        brier = audit["frozen_odds_recomputation"]["brier_component"]
        self.assertEqual((brier["checked"], brier["matched"]), (1, 0))
        self.assertEqual(brier["mismatches"][0]["recomputed_brier_component"], "0.5625")

    def test_malformed_states_fail_closed(self) -> None:
        bad_states = (
            {},
            _state(decisions=[_decision(reason="BOGUS_REASON")]),
            _state(decisions=[_decision("BET", "EV_BELOW_MIN_NET_EV")]),
            _state(decisions=[_decision(decision="VOID", reason="VOID")]),
            _state(positions=[_position("p1"), _position("p1")]),
            _state(settlements=[_settlement("ghost", "WIN")]),
            _state(
                positions=[_position("p1")],
                settlements=[_settlement("p1", "WIN"), _settlement("p1", "LOSS")],
            ),
            # VOID is never silently counted: it is not enabled.
            _state(
                positions=[_position("p1")],
                settlements=[_settlement("p1", "VOID", net_paper_units="0")],
            ),
            _state(
                positions=[_position("p1")],
                settlements=[_settlement("p1", "PUSH")],
            ),
            _state(positions=[_position("p1", decimal_odds="1")]),
        )
        for bad in bad_states:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_paper_pending_scorecard([bad])
        with self.assertRaises(ValueError):
            audit_paper_pending_scorecard([_state()], state_labels=["a", "b"])

    def test_empty_state_reports_not_enough_data(self) -> None:
        audit = audit_paper_pending_scorecard(
            [_state(decisions=[])]
        )
        self.assertEqual(
            audit["pending_inventory"]["pending_positions"]["status"], "NOT_ENOUGH_DATA"
        )
        self.assertEqual(audit["scorecard"]["win_rate"]["status"], "NOT_ENOUGH_DATA")
        self.assertEqual(
            audit["scorecard"]["paper_roi_on_settled_stake"]["status"], "NOT_ENOUGH_DATA"
        )
        self.assertEqual(
            audit["frozen_odds_recomputation"]["brier_component"]["mean_brier"]["status"],
            "NOT_ENOUGH_DATA",
        )

    def test_committed_paper_states_audit_and_artifact(self) -> None:
        states = [
            json.loads((REPOSITORY_ROOT / path).read_text(encoding="utf-8"))
            for path in COMMITTED_STATES
        ]
        audit = audit_paper_pending_scorecard(states, state_labels=list(COMMITTED_STATES))

        pending = audit["pending_inventory"]
        # Committed states hold no positions at all: pending is 0 of 0,
        # reported as NOT_ENOUGH_DATA rather than a fabricated 0%.
        self.assertEqual(pending["pending_positions"]["numerator"], 0)
        self.assertEqual(pending["pending_positions"]["denominator"], 0)
        self.assertEqual(pending["pending_positions"]["status"], "NOT_ENOUGH_DATA")
        self.assertEqual(
            pending["unevaluated_decision_rows"],
            {"numerator": 4, "denominator": 12, "percent": "33.33", "status": "AVAILABLE"},
        )
        self.assertEqual(
            [row["unevaluated_decision_rows"]["numerator"] for row in audit["per_state"]],
            [4, 0],
        )

        coverage = audit["fail_closed_reason_coverage"]
        self.assertEqual(
            coverage["observed_reason_counts"],
            {"EV_BELOW_MIN_NET_EV": 8, "PREDICTION_IDENTITY_INVALID": 4},
        )
        self.assertEqual(coverage["observed_coverage"]["percent"], "8.00")
        self.assertEqual(len(coverage["unobserved_no_bet_reasons"]), 23)

        self.assertEqual(audit["scorecard"]["settled"], 0)
        self.assertEqual(audit["scorecard"]["paper_cost_total"], "0")
        recomputation = audit["frozen_odds_recomputation"]
        self.assertEqual(recomputation["estimated_net_ev"]["checked"], 8)
        self.assertEqual(recomputation["estimated_net_ev"]["matched"], 8)
        self.assertEqual(recomputation["estimated_net_ev"]["not_recomputable"], 4)
        self.assertEqual(recomputation["brier_component"]["checked"], 4)
        self.assertEqual(recomputation["brier_component"]["matched"], 4)

        artifact = json.loads(
            (
                REPOSITORY_ROOT
                / "report/moneyline_paper_decision_v1"
                / "pending_failclosed_scorecard_audit.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(artifact, audit)

    def test_audit_does_not_mutate_inputs(self) -> None:
        state = _state(positions=[_position("p1")])
        original = copy.deepcopy(state)
        audit_paper_pending_scorecard([state])
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
