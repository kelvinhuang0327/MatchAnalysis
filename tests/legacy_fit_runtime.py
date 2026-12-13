"""Detect whether the pinned legacy P13/P22B fitting runtime is usable here.

The challenger training path runs ``_P13_FIT_SCRIPT`` in a separate
interpreter (``P22B_DEFAULT_FIT_RUNTIME``) that must provide numpy and
scikit-learn at the versions recorded in the committed artifacts. That
runtime exists on the maintainer's machine but not on a clean CI runner.
Tests that need it skip with an explicit reason instead of erroring, in the
same way as ``test_reconstruct_moneyline_walk_forward_model``.

The P20A reconstruction of the P13 fit instead imports numpy and
scikit-learn in-process. The legacy-fit CI job provides both runtimes and sets
``MATCHANALYSIS_REQUIRE_FIT_RUNTIME=1`` so neither kind of test can skip there.
"""

from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import subprocess

from match_analysis.application.use_cases.train_moneyline_challenger import (
    P22B_DEFAULT_FIT_RUNTIME,
)

LEGACY_FIT_RUNTIME_SKIP_REASON = (
    "The pinned legacy fit runtime "
    f"({P22B_DEFAULT_FIT_RUNTIME}) with numpy and scikit-learn is not "
    "available in this environment"
)


P13_BACKEND_SKIP_REASON = (
    "The exact legacy P13 fitting backend is not installed in this interpreter"
)


@lru_cache(maxsize=None)
def legacy_fit_runtime_available(runtime: str = P22B_DEFAULT_FIT_RUNTIME) -> bool:
    available = _probe(runtime)
    # The legacy-fit CI job sets this so a missing runtime fails instead of skipping.
    if not available and os.environ.get("MATCHANALYSIS_REQUIRE_FIT_RUNTIME") == "1":
        raise RuntimeError(LEGACY_FIT_RUNTIME_SKIP_REASON)
    return available


def _probe(runtime: str) -> bool:
    if not Path(runtime).is_file():
        return False
    try:
        completed = subprocess.run(
            [runtime, "-c", "import numpy, sklearn"],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


@lru_cache(maxsize=None)
def legacy_p13_backend_available() -> bool:
    available = all(
        importlib.util.find_spec(module) is not None for module in ("numpy", "sklearn")
    )
    if not available and os.environ.get("MATCHANALYSIS_REQUIRE_FIT_RUNTIME") == "1":
        raise RuntimeError(P13_BACKEND_SKIP_REASON)
    return available
