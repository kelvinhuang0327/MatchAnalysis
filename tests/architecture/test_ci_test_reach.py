"""Every committed test must be reachable by some CI job.

``unittest discover`` silently ignores directories without ``__init__.py``,
and tests guarded by a legacy fit runtime skip on the Linux job. Both look
green while checking nothing, so CI must reach them some other way.
"""

from pathlib import Path
import re
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPOSITORY_ROOT / "tests"
CI_WORKFLOW = REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml"

# Runtime guards whose tests can only run in the macOS legacy-fit job.
LEGACY_RUNTIME_GUARD = re.compile(
    r"skipUnless\(\s*(?:legacy_fit_runtime_available|legacy_p13_backend_available)\(\)"
)


def _test_modules() -> list[Path]:
    return sorted(TESTS_ROOT.rglob("test_*.py"))


def _dotted(path: Path) -> str:
    return ".".join(path.relative_to(REPOSITORY_ROOT).with_suffix("").parts)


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


if __name__ == "__main__":
    unittest.main()
