"""Contract tests pinning VOID preconditions (design: docs/void-settlement-design.md).

VOID settlement grading is not implemented. Phase 6 adds only the
authority contract (explicit terminal non-played evidence); these tests
lock the fail-closed behavior so enabling VOID grading must change them
deliberately, together with a decision record.
"""

from __future__ import annotations

from pathlib import Path
import unittest

from match_analysis.application.use_cases.moneyline_paper_decision import (
    SETTLEMENT_VOID,
)
from match_analysis.application.use_cases.p44a_normalized_workflow_input import (
    P44A_VOID_AUTHORITY_INPUT_SCHEMA,
    TERMINAL_NON_PLAYED_STATUS,
    NormalizedResultRecord,
    parse_normalized_result_payload,
    parse_normalized_void_authority_payload,
)


def _payload(status: str) -> dict[str, object]:
    payload = NormalizedResultRecord(
        prediction_row_id="fixture-row-1",
        provider_namespace="MLB_STATS_API",
        provider_game_id="fixture-game-1",
        game_number=1,
        status="FINAL",
        home_score=3,
        away_score=2,
        result_observed_at_utc="2026-08-02T00:30:00Z",
        source_identity="FIXTURE_OFFICIAL_RESULT",
        game_type="R",
    ).to_payload()
    payload["status"] = status
    return payload


def _void_authority_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": P44A_VOID_AUTHORITY_INPUT_SCHEMA,
        "prediction_row_id": "a" * 64,
        "provider_namespace": "MLB_STATS_API",
        "provider_game_id": "fixture-game-1",
        "game_number": 1,
        "status": TERMINAL_NON_PLAYED_STATUS,
        "terminal_reason": "CANCELLED_NO_RESCHEDULE",
        "will_not_be_played_or_completed": True,
        "authority_observed_at_utc": "2026-08-02T00:30:00Z",
        "source_identity": "FIXTURE_OFFICIAL_RESULT",
        "game_type": "R",
    }
    payload.update(overrides)
    return payload


class VoidSettlementContractTests(unittest.TestCase):
    def test_non_final_statuses_fail_closed(self) -> None:
        for status in ("VOID", "Cancelled", "Postponed", "Suspended"):
            with self.subTest(status=status):
                with self.assertRaisesRegex(
                    RuntimeError, "P43A_NON_FINAL_RESULT_FAIL_CLOSED"
                ):
                    parse_normalized_result_payload(_payload(status))

    def test_void_status_constant_reserved_but_unproduced(self) -> None:
        self.assertEqual(SETTLEMENT_VOID, "VOID")
        source_root = Path(__file__).resolve().parents[2] / "src"
        producers = [
            path
            for path in source_root.rglob("*.py")
            if '"status": SETTLEMENT_VOID' in path.read_text(encoding="utf-8")
            or "'status': SETTLEMENT_VOID" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(producers, [])

    def test_void_authority_contract_parses_explicit_terminal_evidence(self) -> None:
        record = parse_normalized_void_authority_payload(_void_authority_payload())
        self.assertEqual(record.status, TERMINAL_NON_PLAYED_STATUS)
        self.assertEqual(record.to_payload(), _void_authority_payload())
        # Contract only: no outcome projection for settlement to consume.
        self.assertFalse(hasattr(record, "to_p40_outcome"))

    def test_void_authority_rejects_non_terminal_statuses(self) -> None:
        for status in ("VOID", "Cancelled", "Postponed", "Suspended", "FINAL"):
            with self.subTest(status=status):
                with self.assertRaisesRegex(
                    RuntimeError, "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED"
                ):
                    parse_normalized_void_authority_payload(
                        _void_authority_payload(status=status)
                    )

    def test_void_authority_requires_explicit_attestation_and_reason(self) -> None:
        for overrides, code in (
            (
                {"will_not_be_played_or_completed": False},
                "VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED",
            ),
            (
                {"will_not_be_played_or_completed": "true"},
                "VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED",
            ),
            (
                {"terminal_reason": "POSTPONED"},
                "VOID_AUTHORITY_REASON_NOT_SUPPORTED_FAIL_CLOSED",
            ),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(RuntimeError, code):
                    parse_normalized_void_authority_payload(
                        _void_authority_payload(**overrides)
                    )
        payload = _void_authority_payload()
        del payload["will_not_be_played_or_completed"]
        with self.assertRaisesRegex(ValueError, "missing keys"):
            parse_normalized_void_authority_payload(payload)

    def test_void_authority_rejects_scores_and_wrong_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "VOID_AUTHORITY_SCORE_FIELDS_REJECTED"):
            parse_normalized_void_authority_payload(
                _void_authority_payload(home_score=0, away_score=0)
            )
        with self.assertRaisesRegex(ValueError, "void authority schema"):
            parse_normalized_void_authority_payload(
                _void_authority_payload(schema_version=None)
            )

    def test_void_authority_does_not_enable_result_or_settlement_path(self) -> None:
        # Even valid authority evidence cannot enter the FINAL result
        # contract, so no VOID settlement can be produced from it yet.
        with self.assertRaises((RuntimeError, ValueError)):
            parse_normalized_result_payload(_void_authority_payload())

    def test_void_support_disclosure_marker_present(self) -> None:
        source = (
            Path(__file__).resolve().parents[2]
            / "src/match_analysis/application/use_cases/moneyline_paper_decision.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT", source
        )


if __name__ == "__main__":
    unittest.main()
