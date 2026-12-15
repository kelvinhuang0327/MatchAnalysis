"""Focused tests for deterministic P13 fold reconstruction."""

from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from match_analysis.application.use_cases.reconstruct_moneyline_walk_forward_model import (
    load_moneyline_walk_forward_fold,
    reconstruct_moneyline_walk_forward_model,
)
from tests.legacy_fit_runtime import (
    LEGACY_FIT_RUNTIME_SKIP_REASON,
    legacy_fit_runtime_available,
)


FIXTURE = (
    REPOSITORY_ROOT
    / "data"
    / "fixtures"
    / "p20a_p13_walk_forward"
    / "fold_wf_001.json"
)

# Fitted by the pinned legacy fit runtime of the macOS CI job. No numpy,
# scikit-learn or scipy build reproduces the original P20A coefficients
# (report/p20a_p13_walk_forward_reconstruction, fingerprint 5a0e7a0a...) bit
# for bit; on this runtime the coefficients and intercept differ by at most
# 7.12e-5 absolute (3.63e-4 relative), and the scaler is identical.
EXPECTED_PROJECTION = {
    "fold_id": "wf_001",
    "feature_names": ["indep_recent_win_rate_delta", "indep_starter_era_delta"],
    "coefficients": ["0.2820168202041153", "-0.09609572693159135"],
    "intercept": "0.19599734610177896",
    "scaler_means": ["-0.004478903507172063", "-0.09830887114456008"],
    "scaler_stds": ["0.2364885946804932", "2.1424749536909156"],
    "train_size": 566,
    "model_type": "logistic_regression",
    "solver": "lbfgs",
    "max_iter": 1000,
}
EXPECTED_FINGERPRINT = "8413fba1c7ff363170d22938896fdc0b8f8836011bb975e843cc84634bc56361"


@unittest.skipUnless(legacy_fit_runtime_available(), LEGACY_FIT_RUNTIME_SKIP_REASON)
class ReconstructMoneylineWalkForwardModelTests(unittest.TestCase):
    maxDiff = None

    def test_reconstruction_is_deterministic(self) -> None:
        fold = load_moneyline_walk_forward_fold(FIXTURE)
        first = reconstruct_moneyline_walk_forward_model(fold)
        second = reconstruct_moneyline_walk_forward_model(fold)
        self.assertEqual(first.to_projection(), second.to_projection())
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())
        self.assertEqual(first.to_projection(), EXPECTED_PROJECTION)
        self.assertEqual(first.fingerprint(), EXPECTED_FINGERPRINT)

    def test_reconstruction_uses_only_training_rows(self) -> None:
        import dataclasses

        fold = load_moneyline_walk_forward_fold(FIXTURE)
        original = reconstruct_moneyline_walk_forward_model(fold)
        changed_row = dataclasses.replace(
            fold.prediction_rows[0],
            target_home_win=1 - int(fold.prediction_rows[0].target_home_win),
        )
        changed_fold = dataclasses.replace(
            fold,
            prediction_rows=(changed_row, *fold.prediction_rows[1:]),
        )
        changed = reconstruct_moneyline_walk_forward_model(changed_fold)
        self.assertEqual(original.to_projection(), changed.to_projection())


if __name__ == "__main__":
    unittest.main()
