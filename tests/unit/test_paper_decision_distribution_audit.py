from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from match_analysis.application.use_cases.paper_decision_distribution_audit import (
    REQUIRED_QUOTE_PROVENANCE_FIELDS,
    audit_paper_decision_states,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_STATES = (
    "report/moneyline_paper_decision_v1/paper_state.json",
    "report/moneyline_paper_decision_v1/p52a_f_identity_fix_v1/paper_state.json",
)


def _quote(**overrides):
    quote = {
        "snapshot_identity": "snap-1",
        "source": "TSL_BLOB3RD",
        "source_identity": {"source_match_id": "1.1"},
        "market": "MONEYLINE",
        "market_code": "MNL",
        "observed_at_utc": "2026-09-30T13:29:02Z",
        "game_identity": {"game_pk": 1, "game_type": "F"},
        "home_decimal_odds": "1.79",
        "away_decimal_odds": "1.71",
    }
    quote.update(overrides)
    return quote


def _decision(decision="NO_BET", reason="EV_BELOW_MIN_NET_EV", quote="complete", **overrides):
    row = {
        "decision_id": overrides.pop("decision_id", "dec-1"),
        "decision": decision,
        "reason_code": reason,
        "decision_at_utc": "2026-09-30T13:29:02Z",
        "game_type": "F",
        "data_mode": "PROSPECTIVE",
        "model_domain_status": "POSTSEASON_OR_NON_R_DIAGNOSTIC",
        "selection": "HOME",
        "decision_identity": {"game_pk": 1},
        "quote_snapshot": _quote() if quote == "complete" else quote,
    }
    row.update(overrides)
    return row


class PaperDecisionDistributionAuditTest(unittest.TestCase):
    def test_distribution_denominator_period_and_cohorts(self) -> None:
        state = {
            "decisions": [
                _decision("BET", "EV_THRESHOLD_MET", decision_id="a"),
                _decision(decision_id="b", decision_at_utc="2026-09-30T07:22:09Z"),
                _decision(
                    decision_id="c",
                    game_type="R",
                    data_mode="FIXTURE",
                    model_domain_status="REGULAR_SEASON",
                    selection="AWAY",
                    decision_identity={"game_pk": 2},
                ),
                _decision(decision_id="d", reason="QUOTE_EXPIRED"),
            ]
        }
        audit = audit_paper_decision_states([state], state_labels=["s1"])

        self.assertEqual(audit["denominator_basis"], "decision rows (not unique games)")
        self.assertEqual(audit["distribution"]["denominator"], 4)
        self.assertEqual(
            audit["distribution"]["bet"],
            {"numerator": 1, "denominator": 4, "percent": "25.00", "status": "AVAILABLE"},
        )
        self.assertEqual(audit["distribution"]["no_bet"]["percent"], "75.00")
        self.assertEqual(
            audit["distribution"]["reason_counts"],
            {"EV_BELOW_MIN_NET_EV": 2, "EV_THRESHOLD_MET": 1, "QUOTE_EXPIRED": 1},
        )
        self.assertEqual(audit["period"]["first_decision_at_utc"], "2026-09-30T07:22:09Z")
        self.assertEqual(audit["period"]["last_decision_at_utc"], "2026-09-30T13:29:02Z")
        self.assertEqual(audit["unique_candidate_games"], {"value": 2, "denominator": 4})
        self.assertEqual(audit["cohorts"]["game_type"]["F"]["denominator"], 3)
        self.assertEqual(audit["cohorts"]["game_type"]["R"]["no_bet"]["percent"], "100.00")
        self.assertEqual(audit["cohorts"]["data_mode"]["FIXTURE"]["denominator"], 1)
        self.assertEqual(audit["per_state"][0]["state"], "s1")
        self.assertEqual(
            audit["void_support"], "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT"
        )

    def test_provenance_completeness_table(self) -> None:
        # (quote, expected missing fields) for every required field, plus
        # absent/empty/blank variants: the whole class, not one sample.
        cases = [(None, list(REQUIRED_QUOTE_PROVENANCE_FIELDS))]
        for field in REQUIRED_QUOTE_PROVENANCE_FIELDS:
            quote = _quote()
            del quote[field]
            cases.append((quote, [field]))
            empty = "" if field not in ("source_identity", "game_identity") else {}
            cases.append((_quote(**{field: empty}), [field]))
            cases.append((_quote(**{field: "   " if isinstance(empty, str) else {}}), [field]))

        for quote, expected_missing in cases:
            with self.subTest(missing=expected_missing, quote=quote):
                audit = audit_paper_decision_states(
                    [{"decisions": [_decision(quote=quote)]}]
                )
                provenance = audit["quote_provenance"]
                self.assertEqual(provenance["complete_all_decisions"]["percent"], "0.00")
                self.assertEqual(provenance["incomplete_decisions"], 1)
                self.assertEqual(
                    provenance["missing_samples"][0]["missing_fields"], expected_missing
                )
                for field in REQUIRED_QUOTE_PROVENANCE_FIELDS:
                    expected = "0.00" if field in expected_missing else "100.00"
                    self.assertEqual(
                        provenance["field_completeness_all_decisions"][field]["percent"],
                        expected,
                    )

    def test_provenance_three_denominators_and_sample_limit(self) -> None:
        rows = [
            _decision("BET", "EV_THRESHOLD_MET", decision_id="bet-ok"),
            _decision(decision_id="no-quote", quote=None, reason="ODDS_SOURCE_NOT_CONFIGURED"),
            _decision(decision_id="partial", quote=_quote(source_identity={})),
            _decision(decision_id="also-no-quote", quote=None),
        ]
        audit = audit_paper_decision_states(
            [{"decisions": rows}], missing_sample_limit=2
        )
        provenance = audit["quote_provenance"]
        self.assertEqual(provenance["complete_all_decisions"]["percent"], "25.00")
        self.assertEqual(
            provenance["complete_with_quote_snapshot"],
            {"numerator": 1, "denominator": 2, "percent": "50.00", "status": "AVAILABLE"},
        )
        self.assertEqual(provenance["complete_bet_decisions"]["percent"], "100.00")
        self.assertEqual(provenance["incomplete_decisions"], 3)
        self.assertEqual(len(provenance["missing_samples"]), 2)
        self.assertFalse(provenance["missing_samples"][0]["quote_snapshot_present"])

    def test_empty_and_malformed_inputs_fail_closed(self) -> None:
        audit = audit_paper_decision_states([{"decisions": []}])
        self.assertEqual(audit["distribution"]["bet"]["status"], "NOT_ENOUGH_DATA")
        self.assertIsNone(audit["distribution"]["bet"]["percent"])
        self.assertIsNone(audit["period"]["first_decision_at_utc"])
        self.assertEqual(
            audit["quote_provenance"]["complete_bet_decisions"]["status"],
            "NOT_ENOUGH_DATA",
        )

        for bad in (
            {},
            {"decisions": "nope"},
            {"decisions": [_decision(decision="VOID")]},
            {"decisions": ["nope"]},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_paper_decision_states([bad])
        with self.assertRaises(ValueError):
            audit_paper_decision_states([{"decisions": []}], state_labels=["a", "b"])
        with self.assertRaises(ValueError):
            audit_paper_decision_states([], missing_sample_limit=-1)

    def test_committed_paper_states_audit(self) -> None:
        states = [
            json.loads((REPOSITORY_ROOT / path).read_text(encoding="utf-8"))
            for path in COMMITTED_STATES
        ]
        audit = audit_paper_decision_states(states, state_labels=list(COMMITTED_STATES))

        self.assertEqual(audit["distribution"]["denominator"], 12)
        self.assertEqual(audit["distribution"]["bet"]["percent"], "0.00")
        self.assertEqual(audit["distribution"]["no_bet"]["percent"], "100.00")
        self.assertEqual(
            audit["distribution"]["reason_counts"],
            {"EV_BELOW_MIN_NET_EV": 8, "PREDICTION_IDENTITY_INVALID": 4},
        )
        self.assertEqual(
            audit["period"]["first_decision_at_utc"], "2026-09-30T07:22:09.477946Z"
        )
        self.assertEqual(audit["period"]["last_decision_at_utc"], "2026-09-30T13:30:00Z")
        self.assertEqual(audit["cohorts"]["game_type"]["F"]["denominator"], 12)
        self.assertEqual(audit["unique_candidate_games"]["value"], 4)
        provenance = audit["quote_provenance"]
        self.assertEqual(provenance["complete_all_decisions"]["percent"], "66.67")
        self.assertEqual(provenance["complete_with_quote_snapshot"]["percent"], "100.00")
        self.assertEqual(
            provenance["complete_bet_decisions"]["status"], "NOT_ENOUGH_DATA"
        )
        self.assertEqual(provenance["incomplete_decisions"], 4)
        self.assertTrue(
            all(
                sample["reason_code"] == "PREDICTION_IDENTITY_INVALID"
                and not sample["quote_snapshot_present"]
                for sample in provenance["missing_samples"]
            )
        )

        # The committed audit artifact must match a fresh recomputation.
        artifact = json.loads(
            (
                REPOSITORY_ROOT
                / "report/moneyline_paper_decision_v1/distribution_provenance_audit.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(artifact, audit)

    def test_audit_does_not_mutate_inputs(self) -> None:
        state = {"decisions": [_decision(quote=_quote(source_identity={}))]}
        original = copy.deepcopy(state)
        audit_paper_decision_states([state])
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
