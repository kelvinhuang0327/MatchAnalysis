"""Reconstruct the bounded committed P13 Moneyline fold model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from ...baseball.domain.moneyline_walk_forward_fold import (
    MoneylineWalkForwardFold,
    ReconstructedWalkForwardModel,
)
from .train_moneyline_challenger import (
    P22B_DEFAULT_FIT_RUNTIME,
    P22B_STOP_FIT_RUNTIME_UNAVAILABLE,
    fit_moneyline_feature_rows,
)


STOP_MATCHANALYSIS_P20A_DEPENDENCY_REQUIREMENT = (
    "STOP_MATCHANALYSIS_P20A_DEPENDENCY_REQUIREMENT"
)


class P20ADependencyRequirement(RuntimeError):
    """Raised when the exact committed P13 fitting backend is unavailable."""


def load_moneyline_walk_forward_fold(
    path: Union[str, Path],
) -> MoneylineWalkForwardFold:
    """Load one explicit committed bounded fold without network or database access."""

    fixture_path = Path(path)
    projection = json.loads(fixture_path.read_text(encoding="utf-8"))
    return MoneylineWalkForwardFold.from_projection(projection)


def reconstruct_moneyline_walk_forward_model(
    fold: MoneylineWalkForwardFold,
    *,
    fit_runtime: Union[str, Path] = P22B_DEFAULT_FIT_RUNTIME,
) -> ReconstructedWalkForwardModel:
    """Fit exactly the legacy P13 standardized logistic model for one fold."""

    if not isinstance(fold, MoneylineWalkForwardFold):
        raise TypeError("fold must be a MoneylineWalkForwardFold")
    if not fold.point_in_time_safe():
        raise ValueError("fold is not point-in-time safe")

    # The fit itself mirrors the committed P13 implementation: fold-only
    # mean/std standardization, constant-column std fallback, then
    # LogisticRegression(max_iter=1000, solver="lbfgs") with default penalty/C.
    # It runs in the pinned fit runtime shared with P22B, because the
    # committed fingerprints depend on the exact numpy/scikit-learn build.
    try:
        state = fit_moneyline_feature_rows(
            [row.feature_vector for row in fold.training_rows],
            [int(row.target_home_win) for row in fold.training_rows],
            fit_runtime=fit_runtime,
            feature_count=len(fold.feature_names),
        )
    except RuntimeError as exc:
        if not str(exc).startswith(P22B_STOP_FIT_RUNTIME_UNAVAILABLE):
            raise
        raise P20ADependencyRequirement(
            f"{STOP_MATCHANALYSIS_P20A_DEPENDENCY_REQUIREMENT}: "
            "NumPy and scikit-learn are required by the committed P13 fit "
            f"({exc})"
        ) from exc

    return ReconstructedWalkForwardModel(
        fold_id=fold.fold_id,
        feature_names=fold.feature_names,
        coefficients=state.coefficients,
        intercept=state.intercept,
        scaler_means=state.scaler_means,
        scaler_stds=state.scaler_stds,
        train_size=len(fold.training_rows),
    )


def reconstruct_moneyline_walk_forward_model_from_path(
    path: Union[str, Path],
) -> tuple[MoneylineWalkForwardFold, ReconstructedWalkForwardModel]:
    """Load and fit the bounded fold in one deterministic operation."""

    fold = load_moneyline_walk_forward_fold(path)
    return fold, reconstruct_moneyline_walk_forward_model(fold)
