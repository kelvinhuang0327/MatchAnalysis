"""Table-driven guard for E1/E2/E3 (docs/reproducibility-provenance.md).

Whole drift classes, not single cases: the E1 checklist must match the
committed rebaselined artifacts, the E2 inventory must cover every
fixture entry exactly once with a synthetic/non-synthetic class, and the
E3 pin table must match CI and AGENTS.md.
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/reproducibility-provenance.md"


def _section_rows(heading: str) -> list[list[str]]:
    text = DOC.read_text(encoding="utf-8")
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows[1:]  # drop header


class ReproducibilityProvenanceTests(unittest.TestCase):
    def test_e1_checklist_matches_committed_artifacts(self) -> None:
        rows = {row[0]: row for row in _section_rows("## E1")}
        model = json.loads(
            (ROOT / "report/p20a_p13_walk_forward_reconstruction"
             / "reconstructed_model.json").read_text(encoding="utf-8"))
        summary = json.loads(
            (ROOT / "report/p20a_p13_walk_forward_reconstruction"
             / "summary.json").read_text(encoding="utf-8"))
        fold = json.loads(
            (ROOT / "data/fixtures/p20a_p13_walk_forward"
             / "fold_wf_001.json").read_text(encoding="utf-8"))
        expected = {
            "reconstructed_model_fingerprint": model["fingerprint"],
            "legacy_source_commit": fold["legacy_source_commit"],
            "legacy_source_tree": fold["legacy_source_tree"],
            "fold_fingerprint": summary["fold_fingerprint"],
            "candidate_set_fingerprint": summary["candidate_set_fingerprint"],
        }
        for item, value in expected.items():
            with self.subTest(item=item):
                self.assertIn(value, rows[item][1])
        # The rerun test pins the same fingerprint a third party must get.
        recon_test = (ROOT / "tests/unit"
                      / "test_reconstruct_moneyline_walk_forward_model.py"
                      ).read_text(encoding="utf-8")
        self.assertIn(model["fingerprint"], recon_test)
        for report in ("p20a_p13_walk_forward_reconstruction",
                       "p20b_first_non_synthetic_historical_feedback",
                       "p21a_non_synthetic_learning_candidates"):
            with self.subTest(report=report):
                self.assertIn(report, rows["regenerated_reports"][1])
                self.assertTrue((ROOT / "report" / report).is_dir())
        self.assertIn("test_reconstruct_moneyline_walk_forward_model",
                      rows["rerun_command"][1])

    def test_e2_inventory_covers_every_fixture_exactly_once(self) -> None:
        rows = _section_rows("## E2")
        indexed = {}
        for row in rows:
            name = row[0].strip("`")
            with self.subTest(fixture=name):
                self.assertNotIn(name, indexed, f"duplicate row: {name}")
                self.assertIn(row[1], ("synthetic", "non-synthetic", "mixed"))
                self.assertTrue(row[2], f"no source: {name}")
                self.assertTrue(row[3], f"no update procedure: {name}")
                if row[1] == "synthetic":
                    self.assertRegex(row[2].lower(),
                                     r"synthetic|hand-constructed")
            indexed[name] = row[1]
        on_disk = {
            f"{base}/{entry.name}"
            for base in ("data/fixtures", "tests/fixtures")
            for entry in (ROOT / base).iterdir()
        }
        external = {name for name in indexed if name.startswith("external:")}
        self.assertEqual(set(indexed) - external, on_disk)
        self.assertEqual(len(external), 2)
        # External pins in the doc must match the CI sha256 pins.
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        for row in rows:
            if row[0].strip("`").startswith("external:"):
                digest = re.search(r"\b[0-9a-f]{64}\b", row[2]).group(0)
                self.assertIn(digest, ci)

    def test_e3_pin_table_matches_ci_and_agents(self) -> None:
        rows = {row[0]: row for row in _section_rows("## E3")}
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for pin in ("numpy", "scipy", "scikit-learn"):
            spec = rows[pin][1].strip("`")
            with self.subTest(pin=spec):
                self.assertRegex(spec, rf"^{pin}==\d+\.\d+\.\d+$")
                self.assertIn(spec, ci)
                self.assertIn(spec, agents)
        self.assertIn("3.9.6", rows["interpreter"][1])
        self.assertIn("3.9.6", ci)
        self.assertIn('python-version: "3.14"', ci)
        text = DOC.read_text(encoding="utf-8")
        for required in ("fit\ndifference", "fingerprint", "superseded",
                         "void_grading_enabled: false"):
            self.assertIn(required.replace("\n", " "), text.replace("\n", " "))


if __name__ == "__main__":
    unittest.main()
