"""Table-driven guard for D1 (contract x characterization mapping) and
E4 (report index current/superseded).

The whole class of drift is covered, not single cases: every contract
table row must point at an existing test, and every report directory
must be indexed exactly once with a valid status.
"""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_REF = re.compile(r"`(tests/[\w/]+\.py)::(\w+)::(test_\w+)`")


def _table_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)
    return rows


def _defined_tests(relative: str) -> dict[str, set[str]]:
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    defined: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            defined[node.name] = {
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef)
            }
    return defined


class ContractAndReportIndexTests(unittest.TestCase):
    def test_every_contract_row_points_at_existing_test(self) -> None:
        rows = _table_rows(ROOT / "docs/settlement-contract.md")
        data_rows = [row for row in rows if row[0] not in ("Game state", "VOID contract clause")]
        self.assertGreaterEqual(len(data_rows), 15)
        cache: dict[str, dict[str, set[str]]] = {}
        for row in data_rows:
            with self.subTest(row=row[0]):
                refs = TEST_REF.findall(" | ".join(row))
                self.assertTrue(refs, f"contract row has no test reference: {row[0]}")
                for relative, class_name, test_name in refs:
                    cache.setdefault(relative, _defined_tests(relative))
                    self.assertIn(
                        test_name,
                        cache[relative].get(class_name, set()),
                        f"{relative}::{class_name}::{test_name} does not exist",
                    )

    def test_void_rows_stay_contract_only_not_enabled(self) -> None:
        text = (ROOT / "docs/settlement-contract.md").read_text(encoding="utf-8")
        self.assertIn("void_grading_enabled: false", text)
        self.assertIn(
            "void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT", text
        )
        void_rows = [
            row
            for row in _table_rows(ROOT / "docs/settlement-contract.md")
            if "test_void_settlement_contract.py" in " | ".join(row)
        ]
        self.assertGreaterEqual(len(void_rows), 8)

    def test_report_index_covers_every_report_directory_exactly_once(self) -> None:
        rows = _table_rows(ROOT / "report/README.md")
        indexed = {}
        for row in rows:
            if row[0] == "Report":
                continue
            name = row[0].strip("`")
            with self.subTest(report=name):
                self.assertNotIn(name, indexed, f"duplicate index row: {name}")
                self.assertIn(row[1], ("current", "superseded"))
                self.assertTrue(row[2], f"index row has no basis: {name}")
                if row[1] == "superseded":
                    self.assertIn("superseded by", row[2])
            indexed[name] = row[1]
        on_disk = {
            entry.name
            for entry in (ROOT / "report").iterdir()
            if entry.is_dir()
        }
        self.assertEqual(set(indexed), on_disk)

    def test_rebaselined_reports_note_8413fba1(self) -> None:
        rows = {
            row[0].strip("`"): row
            for row in _table_rows(ROOT / "report/README.md")
            if row[0] != "Report"
        }
        for name in (
            "p20a_p13_walk_forward_reconstruction",
            "p20b_first_non_synthetic_historical_feedback",
            "p21a_non_synthetic_learning_candidates",
        ):
            with self.subTest(report=name):
                self.assertEqual(rows[name][1], "current")
                self.assertIn("8413fba1", rows[name][2])
                self.assertIn("superseded", rows[name][2])


if __name__ == "__main__":
    unittest.main()
