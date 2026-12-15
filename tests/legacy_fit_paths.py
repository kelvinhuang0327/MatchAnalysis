"""Decide whether a CI run needs the macOS legacy-fit job.

The job is slow and runs on macOS, so pull requests run it only when they
change a path in ``LEGACY_FIT_PATHS``; pushes always run it. CI calls
``python3 tests/legacy_fit_paths.py``, which logs the decision and writes
``run=true|false`` to ``$GITHUB_OUTPUT``.

An entry ending in ``/`` covers every file under that directory; any other
entry is one exact file. ``tests/architecture/test_ci_test_reach.py`` fails
when a module the legacy-fit tests import (transitively) or a repository
file they read is not covered here.
"""

import os
import subprocess
import sys
from typing import Iterable, List, Optional, Sequence

LEGACY_FIT_PATHS = (
    # The job definition, this filter and the uv environment it runs in.
    ".github/workflows/ci.yml",
    "tests/legacy_fit_paths.py",
    "pyproject.toml",
    "uv.lock",
    # Legacy-fit tests and everything they import.
    "tests/__init__.py",
    "tests/legacy_fit_runtime.py",
    "tests/characterization/__init__.py",
    "tests/characterization/test_p22b_deterministic_challenger_training.py",
    "tests/interfaces/__init__.py",
    "tests/interfaces/cli/__init__.py",
    "tests/interfaces/cli/test_offline_moneyline_retraining_baseline_cli.py",
    "tests/interfaces/cli/test_rolling_moneyline_oos_cli.py",
    "tests/interfaces/cli/test_train_moneyline_challenger_cli.py",
    "tests/unit/__init__.py",
    "tests/unit/test_offline_moneyline_retraining_baseline.py",
    "tests/unit/test_reconstruct_moneyline_walk_forward_model.py",
    "tests/unit/test_rolling_moneyline_oos.py",
    "tests/unit/test_train_moneyline_challenger.py",
    "src/match_analysis/__init__.py",
    "src/match_analysis/application/__init__.py",
    "src/match_analysis/application/ports/__init__.py",
    "src/match_analysis/application/ports/legacy_prediction_source.py",
    "src/match_analysis/application/ports/legacy_schedule_source.py",
    "src/match_analysis/application/use_cases/__init__.py",
    "src/match_analysis/application/use_cases/acquire_future_moneyline_history.py",
    "src/match_analysis/application/use_cases/evaluate_moneyline_challenger_oos.py",
    "src/match_analysis/application/use_cases/evaluate_multifold_moneyline_oos.py",
    "src/match_analysis/application/use_cases/future_moneyline_fold_artifacts.py",
    "src/match_analysis/application/use_cases/generate_moneyline_predictions.py",
    "src/match_analysis/application/use_cases/import_legacy_prediction_snapshot.py",
    "src/match_analysis/application/use_cases/import_legacy_schedule_snapshot.py",
    "src/match_analysis/application/use_cases/link_legacy_quarantine_snapshots.py",
    "src/match_analysis/application/use_cases/materialize_future_moneyline_fold.py",
    "src/match_analysis/application/use_cases/moneyline_challenger_artifacts.py",
    "src/match_analysis/application/use_cases/moneyline_inference_artifacts.py",
    "src/match_analysis/application/use_cases/moneyline_oos_comparison_artifacts.py",
    "src/match_analysis/application/use_cases/moneyline_walk_forward_artifacts.py",
    "src/match_analysis/application/use_cases/multifold_moneyline_oos_artifacts.py",
    "src/match_analysis/application/use_cases/offline_moneyline_retraining_artifacts.py",
    "src/match_analysis/application/use_cases/offline_moneyline_retraining_baseline.py",
    "src/match_analysis/application/use_cases/reconstruct_moneyline_walk_forward_model.py",
    "src/match_analysis/application/use_cases/rolling_moneyline_oos.py",
    "src/match_analysis/application/use_cases/rolling_moneyline_oos_artifacts.py",
    "src/match_analysis/application/use_cases/train_moneyline_challenger.py",
    "src/match_analysis/baseball/__init__.py",
    "src/match_analysis/baseball/domain/__init__.py",
    "src/match_analysis/baseball/domain/canonical_utc.py",
    "src/match_analysis/baseball/domain/future_evaluation_fold.py",
    "src/match_analysis/baseball/domain/game.py",
    "src/match_analysis/baseball/domain/moneyline_feature_snapshot.py",
    "src/match_analysis/baseball/domain/moneyline_model_artifact.py",
    "src/match_analysis/baseball/domain/moneyline_oos_comparison.py",
    "src/match_analysis/baseball/domain/moneyline_walk_forward_fold.py",
    "src/match_analysis/baseball/domain/participant_identity_resolution.py",
    "src/match_analysis/baseball/domain/prediction.py",
    "src/match_analysis/baseball/domain/prediction_admission.py",
    "src/match_analysis/baseball/domain/prediction_source_observation.py",
    "src/match_analysis/baseball/domain/pregame_eligibility.py",
    "src/match_analysis/baseball/domain/quarantine_link.py",
    "src/match_analysis/baseball/domain/schedule.py",
    "src/match_analysis/baseball/domain/schedule_game_materialization.py",
    "src/match_analysis/baseball/domain/schedule_identity_candidate.py",
    "src/match_analysis/baseball/domain/schedule_observation.py",
    "src/match_analysis/baseball/domain/schedule_snapshot.py",
    "src/match_analysis/baseball/domain/supervised_training_example.py",
    "src/match_analysis/core/",
    "src/match_analysis/infrastructure/__init__.py",
    "src/match_analysis/infrastructure/providers/mlb_official_historical_source.py",
    "src/match_analysis/interfaces/__init__.py",
    "src/match_analysis/interfaces/cli/__init__.py",
    "src/match_analysis/interfaces/cli/offline_moneyline_retraining_baseline.py",
    "src/match_analysis/interfaces/cli/rolling_moneyline_oos.py",
    "src/match_analysis/interfaces/cli/train_moneyline_challenger.py",
    # Committed fixtures and artifacts those modules and tests read.
    "data/fixtures/p20a_p13_walk_forward/fold_wf_001.json",
    "data/fixtures/p21b_multifold_historical/",
    "data/fixtures/p23b_future_folds/",
    "data/fixtures/p23f2_official_2026_history/",
    "report/p21b_contiguous_multifold_historical_candidates/summary.json",
    "report/p22a_game_level_training_dataset/",
    "report/p22b_moneyline_challenger/",
    "report/p23a_strictly_future_oos/comparisons.jsonl",
    "report/p23a_strictly_future_oos/summary.json",
    "report/p23f2_official_future_fold/",
    "report/p36a_offline_moneyline_retraining_baseline/model_artifact.json",
    "report/p36a_offline_moneyline_retraining_baseline/summary.json",
)


def covered(path: str, entries: Sequence[str] = LEGACY_FIT_PATHS) -> bool:
    return any(
        path.startswith(entry) if entry.endswith("/") else path == entry
        for entry in entries
    )


def decide(event_name: str, changed_paths: Optional[Iterable[str]]) -> List[str]:
    """Return the reasons to run the job; an empty list means skip it."""
    if event_name != "pull_request":
        return [f"{event_name} event always runs the legacy-fit job"]
    if changed_paths is None:
        return ["changed files unknown"]
    return [path for path in changed_paths if covered(path)]


def _pull_request_changes() -> Optional[List[str]]:
    # On pull_request, HEAD is the merge commit and HEAD^1 the base branch tip.
    completed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD^1", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        print(completed.stderr, file=sys.stderr)
        return None
    return completed.stdout.split()


def main() -> int:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    changes = _pull_request_changes() if event_name == "pull_request" else []
    reasons = decide(event_name, changes)
    run = "true" if reasons else "false"
    if changes:
        print(f"{len(changes)} changed file(s)")
    for reason in reasons:
        print(f"affects legacy fit: {reason}")
    print(f"run={run}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"run={run}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
