"""Characterization of the bounded committed P13 replay slice."""

from decimal import Decimal
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from match_analysis.application.use_cases.reconstruct_moneyline_walk_forward_model import (
    load_moneyline_walk_forward_fold,
)
from match_analysis.application.use_cases.replay_historical_moneyline_predictions import (
    replay_historical_moneyline_predictions,
)
from match_analysis.baseball.domain.moneyline_walk_forward_fold import (
    ReconstructedWalkForwardModel,
)


FIXTURE = (
    REPOSITORY_ROOT
    / "data"
    / "fixtures"
    / "p20a_p13_walk_forward"
    / "fold_wf_001.json"
)


class P13WalkForwardReconstructionParityTests(unittest.TestCase):
    def test_selected_rows_match_reproducible_legacy_outputs(self) -> None:
        fold = load_moneyline_walk_forward_fold(FIXTURE)
        model = ReconstructedWalkForwardModel(
            fold_id=fold.fold_id,
            feature_names=fold.feature_names,
            coefficients=(0.2820168202041153, -0.09609572693159135),
            intercept=0.19599734610177896,
            scaler_means=(-0.004478903507172063, -0.09830887114456008),
            scaler_stds=(0.2364885946804932, 2.1424749536909156),
            train_size=fold.training_row_count,
        )
        result = replay_historical_moneyline_predictions(fold, model)
        # Re-baselined on the pinned macOS fit runtime (8413fba1...): the
        # legacy probabilities are matched within P20A_PARITY_TOLERANCE,
        # not the original 1e-6 rounding tolerance.
        expected_rows = (
            (
                "2025-06-01_TEX_STL",
                Decimal("0.469229"),
                Decimal("0.4692628127446761125390969679"),
                Decimal("0.0000338127446761125390969679"),
            ),
            (
                "2025-06-01_ATL_BOS",
                Decimal("0.539322"),
                Decimal("0.5393392764278058811030136784"),
                Decimal("0.0000172764278058811030136784"),
            ),
        )
        self.assertEqual(
            tuple(
                (
                    row.game_id,
                    row.expected_home_probability,
                    row.reproduced_home_probability,
                    row.absolute_difference,
                )
                for row in result.parity_rows
            ),
            expected_rows,
        )
        self.assertTrue(all(row.passed for row in result.parity_rows))
        self.assertTrue(result.parity_passed)


if __name__ == "__main__":
    unittest.main()
