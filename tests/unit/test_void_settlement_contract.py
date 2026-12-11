"""Contract tests pinning VOID preconditions (design: docs/void-settlement-design.md).

VOID settlement is not implemented. These tests lock the current
fail-closed behavior so a future VOID implementation must change them
deliberately, together with a decision record.
"""

from __future__ import annotations

from pathlib import Path
import unittest

from match_analysis.application.use_cases.moneyline_paper_decision import (
    SETTLEMENT_VOID,
)
from match_analysis.application.use_cases.p44a_normalized_workflow_input import (
    NormalizedResultRecord,
    parse_normalized_result_payload,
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
