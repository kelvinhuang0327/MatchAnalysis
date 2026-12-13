"""Every committed test must be reachable by some CI job.

``unittest discover`` silently ignores directories without ``__init__.py``,
and tests guarded by a legacy fit runtime skip on the Linux job. Both look
green while checking nothing, so CI must reach them some other way.
"""

import ast
from pathlib import Path
import re
import unittest

from tests.legacy_fit_paths import LEGACY_FIT_PATHS, covered, decide


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPOSITORY_ROOT / "tests"
CI_WORKFLOW = REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml"

# Tests behind this guard can only run in the macOS legacy-fit job.
LEGACY_RUNTIME_GUARD = re.compile(r"skipUnless\(\s*legacy_fit_runtime_available\(\)")
# Committed repository files that code may read by a relative path literal.
REPOSITORY_FILE_LITERAL = re.compile(r"(?:data|report|examples|tests/fixtures)/")
# Files the legacy-fit job depends on without importing them.
LEGACY_FIT_JOB_FILES = (
    ".github/workflows/ci.yml",
    "tests/legacy_fit_paths.py",
    "pyproject.toml",
    "uv.lock",
)
SOURCE_ROOTS = (REPOSITORY_ROOT / "src", REPOSITORY_ROOT)


def _test_modules() -> list[Path]:
    return sorted(TESTS_ROOT.rglob("test_*.py"))


def _dotted(path: Path) -> str:
    return ".".join(path.relative_to(REPOSITORY_ROOT).with_suffix("").parts)


def _legacy_fit_job_modules() -> set[str]:
    return set(re.findall(r"\btests(?:\.\w+)+", CI_WORKFLOW.read_text(encoding="utf-8")))


def _module_file(dotted: str) -> Path | None:
    for root in SOURCE_ROOTS:
        candidate = root.joinpath(*dotted.split("."))
        for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
            if path.is_file():
                return path
    return None


def _package_parts(path: Path) -> tuple[str, ...]:
    root = next(root for root in SOURCE_ROOTS if path.is_relative_to(root))
    return path.relative_to(root).with_suffix("").parts


def _imported_names(path: Path) -> set[str]:
    package = _package_parts(path)[:-1]
    names = {".".join(package[:end]) for end in range(1, len(package) + 1)}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join([*base, *([node.module] if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def _import_closure(modules: set[str]) -> set[Path]:
    """Repository files the given modules import, directly or transitively."""
    seen: set[Path] = set()
    pending = [_module_file(module) for module in modules]
    while pending:
        path = pending.pop()
        if path is None or path in seen:
            continue
        seen.add(path)
        pending.extend(_module_file(name) for name in _imported_names(path))
    return seen


def _repository_files_read_by(paths: set[Path]) -> set[Path]:
    """Committed files named by a relative path literal in the given modules."""
    named = {
        REPOSITORY_ROOT / node.value
        for path in paths
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and REPOSITORY_FILE_LITERAL.match(node.value)
    }
    return {
        file
        for path in named
        for file in ([path] if path.is_file() else path.rglob("*"))
        if file.is_file()
    }


class CiTestReachTests(unittest.TestCase):
    def test_every_test_directory_is_discoverable(self) -> None:
        unreachable = sorted(
            str(directory.relative_to(REPOSITORY_ROOT))
            for module in _test_modules()
            for directory in [module.parent, *module.parent.parents]
            if directory.is_relative_to(TESTS_ROOT)
            and not (directory / "__init__.py").is_file()
        )
        self.assertEqual(sorted(set(unreachable)), [])

    def test_every_legacy_runtime_test_runs_in_the_legacy_fit_job(self) -> None:
        workflow = CI_WORKFLOW.read_text(encoding="utf-8")
        listed = set(re.findall(r"\btests(?:\.\w+)+", workflow))
        guarded = {
            _dotted(module)
            for module in _test_modules()
            if LEGACY_RUNTIME_GUARD.search(module.read_text(encoding="utf-8"))
        }

        self.assertTrue(guarded)
        self.assertEqual(sorted(guarded - listed), [])

    def test_legacy_fit_path_filter_covers_what_the_job_depends_on(self) -> None:
        modules = _import_closure(_legacy_fit_job_modules())
        required = {
            "imported module": modules,
            "file read by path": _repository_files_read_by(modules),
            "job file": {REPOSITORY_ROOT / name for name in LEGACY_FIT_JOB_FILES},
        }

        self.assertGreater(len(modules), len(_legacy_fit_job_modules()))
        for kind, paths in required.items():
            with self.subTest(kind=kind):
                relative = {path.relative_to(REPOSITORY_ROOT).as_posix() for path in paths}
                self.assertTrue(relative)
                self.assertEqual(sorted(p for p in relative if not covered(p)), [])

    def test_every_legacy_fit_path_filter_entry_exists(self) -> None:
        missing = [
            entry
            for entry in LEGACY_FIT_PATHS
            if not (
                (REPOSITORY_ROOT / entry).is_dir()
                if entry.endswith("/")
                else (REPOSITORY_ROOT / entry).is_file()
            )
        ]
        self.assertEqual(missing, [])

    def test_legacy_fit_job_decision(self) -> None:
        cases = (
            ("push", [], True),
            ("workflow_dispatch", [], True),
            ("schedule", [], True),
            ("pull_request", None, True),
            ("pull_request", [], False),
            ("pull_request", ["README.md", "docs/notes.md"], False),
            ("pull_request", ["src/match_analysis/interfaces/cli/adapt_p35a_pregame_input.py"], False),
            ("pull_request", ["report/p22a_game_level_training_dataset_v2/summary.json"], False),
            ("pull_request", [".github/workflows/ci.yml"], True),
            ("pull_request", ["uv.lock"], True),
            ("pull_request", ["docs/notes.md", "src/match_analysis/core/time.py"], True),
            ("pull_request", ["tests/unit/test_rolling_moneyline_oos.py"], True),
            ("pull_request", ["report/p22b_moneyline_challenger/model_artifact.json"], True),
            ("pull_request", ["data/fixtures/p23b_future_folds/wf_005/results.jsonl"], True),
        )
        for event, changed, expected in cases:
            with self.subTest(event=event, changed=changed):
                self.assertEqual(bool(decide(event, changed)), expected)


if __name__ == "__main__":
    unittest.main()
