"""Forward results are reported per market and gameType, never mixed."""

from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from match_analysis.application.use_cases.p50c_prediction_run_ledger import (
    CLASSIFICATION_HISTORICAL_REHEARSAL,
    CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION,
    P50C_REPORT_RELATIVE_PATH,
    MoneylineQuoteMatches,
    compute_forward_prediction_summary,
    format_forward_summary_lines,
    get_p50c_forward_summary,
    load_moneyline_quote_matches,
    read_json_object,
    write_p50c_forward_summary,
)
from match_analysis.interfaces.cli import (
    run_p50c_prediction_lifecycle,
    run_run_line_prediction_lifecycle,
)


ROOT = Path(__file__).resolve().parents[2]
LEDGER = P50C_REPORT_RELATIVE_PATH / "ledger"
QUOTES = Path("report/moneyline_paper_decision_v1")
SOURCES = ROOT / "examples/method_loop_v1/forward_market_baseline_sources.json"
# The ledger is append-only: its first 87 rows are the evidence audited here.
AUDITED_LEDGER_ROWS = 87
MISSING = object()


def _row(
    index,
    *,
    market_id=MISSING,
    nested_market_id=MISSING,
    game_type="R",
    correct=True,
    push=False,
    moneyline_probabilities=True,
    game=None,
    classification=CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION,
):
    model = {"model_probability": "0.6"}
    if moneyline_probabilities:
        model |= {"p_home": "0.6", "p_away": "0.4"}
    evaluation = {
        "is_correct": None if push else correct,
        "is_push": push,
        "correctness_target": int(correct and not push),
        "brier_component": "0.0" if push else ("0.16" if correct else "0.36"),
        "log_loss_component": "0.0" if push else ("0.510826" if correct else "0.916291"),
    }
    if nested_market_id is not MISSING:
        evaluation["market_id"] = nested_market_id
    row = {
        "run_id": "run",
        "run_classification": classification,
        "prediction_identity": {"prediction_fingerprint": f"fp{index}"},
        "game_identity": {
            "provider_namespace": "MLB_STATS_API",
            "provider_game_id": str(index if game is None else game),
            "game_number": 1,
            "game_type": game_type,
            "official_date": "2026-08-18",
        },
        "model_identity": model,
        "evaluation": evaluation,
    }
    if market_id is not MISSING:
        row["market_id"] = market_id
    return row


def _copy_audited_tree(root):
    for name in json.loads(SOURCES.read_bytes())["files"]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    ledger = root / LEDGER / "prediction_forward_ledger.jsonl"
    ledger.write_bytes(b"".join(ledger.read_bytes().splitlines(True)[:AUDITED_LEDGER_ROWS]))
    return root / LEDGER


class ForwardSummaryGroupingTests(unittest.TestCase):
    def test_every_row_lands_in_exactly_one_market_and_game_type(self):
        no_probabilities = {"moneyline_probabilities": False}
        run_line = {"market_id": "run_line", **no_probabilities}
        # name, rows, expected {(market, gameType): (correct, sample)}
        cases = (
            ("empty ledger", [], {}),
            (
                "moneyline only",
                [{"market_id": "moneyline"}, {"market_id": "MONEYLINE", "correct": False}],
                {("moneyline", "R"): (1, 2)},
            ),
            ("run line only", [run_line, run_line], {("run_line", "R"): (2, 2)}),
            (
                "mixed markets",
                [{"market_id": "moneyline", "correct": False}, run_line, run_line,
                 {"market_id": "total", **no_probabilities}],
                {("moneyline", "R"): (0, 1), ("run_line", "R"): (2, 2), ("total", "R"): (1, 1)},
            ),
            ("missing market with moneyline probabilities", [{}], {("moneyline", "R"): (1, 1)}),
            ("missing market without proof", [no_probabilities], {("unknown", "R"): (1, 1)}),
            (
                "market only on a nested block",
                [{"nested_market_id": "run_line"}],
                {("run_line", "R"): (1, 1)},
            ),
            (
                "conflicting markets",
                [{"market_id": "moneyline", "nested_market_id": "run_line"}],
                {("unknown", "R"): (1, 1)},
            ),
            (
                "unrecognised market",
                [{"market_id": "first_five"}, {}],
                {("unknown:first_five", "R"): (1, 1), ("moneyline", "R"): (1, 1)},
            ),
            ("blank market", [{"market_id": " "}], {("unknown", "R"): (1, 1)}),
            ("non-text market", [{"market_id": 7}], {("unknown", "R"): (1, 1)}),
            (
                "postseason",
                [{}, {"game_type": "F", "correct": False}, {**run_line, "game_type": "W"}],
                {("moneyline", "R"): (1, 1), ("moneyline", "F"): (0, 1), ("run_line", "W"): (1, 1)},
            ),
            (
                "push is settled but not graded",
                [run_line, {**run_line, "push": True}],
                {("run_line", "R"): (1, 1)},
            ),
            (
                "rehearsal is not a forward result",
                [{"classification": CLASSIFICATION_HISTORICAL_REHEARSAL}],
                {},
            ),
        )
        for name, specs, expected in cases:
            with self.subTest(name):
                rows = [_row(index, **spec) for index, spec in enumerate(specs)]
                summary = compute_forward_prediction_summary(rows)
                actual = {
                    (market, game_type): (cohort["correct_count"], cohort["sample_count"])
                    for market, by_type in summary["market_cohorts"].items()
                    for game_type, cohort in by_type.items()
                }
                self.assertEqual(actual, expected)
                self.assertEqual(
                    (summary["correct_count"], summary["PREDICTION_FORWARD_SAMPLE_COUNT"]),
                    expected.get(("moneyline", "R"), (0, 0)),
                )
                self.assertEqual(
                    summary["all_market_record_count"],
                    sum(
                        cohort["settled_prediction_count"]
                        for by_type in summary["market_cohorts"].values()
                        for cohort in by_type.values()
                    ),
                )
                self.assertFalse(summary["sample_sufficient"])
                lines = format_forward_summary_lines(summary)
                self.assertEqual(
                    sum("不能下結論" in line for line in lines),
                    len(expected) + (("moneyline", "R") not in expected),
                )
                unknown_lines = [line for line in lines if line.startswith("未知盤口")]
                self.assertEqual(
                    len(unknown_lines), sum(key[0].startswith("unknown") for key in expected)
                )

    def test_priced_games_decide_whether_the_headline_can_conclude(self):
        def matches(*indexes):
            return MoneylineQuoteMatches("COMPARED", frozenset(("run", f"fp{i}") for i in indexes))

        regular = [_row(index) for index in range(50)]
        unreadable = MoneylineQuoteMatches("QUOTE_COMPARISON_FAILED:ValueError", None)
        cases = (
            ("no quotes", regular, matches(), "0/50", False),
            ("one short", regular, matches(*range(49)), "49/50", False),
            ("threshold", regular, matches(*range(50)), "50/50", True),
            ("same game twice", regular[:49] + [_row(49, game=0)], matches(*range(50)), "49/50", False),
            ("other market", [_row(i, market_id="run_line") for i in range(50)],
             matches(*range(50)), "0/50", False),
            ("postseason", [_row(i, game_type="F") for i in range(50)],
             matches(*range(50)), "0/50", False),
            ("unreadable quotes are not zero", regular, unreadable, "UNKNOWN/50", False),
        )
        for name, rows, quote_matches, progress, sufficient in cases:
            with self.subTest(name):
                summary = compute_forward_prediction_summary(rows, quote_matches=quote_matches)
                self.assertEqual(summary["priced_regular_season_moneyline"]["progress"], progress)
                self.assertIs(summary["sample_sufficient"], sufficient)
                self.assertEqual("不能下結論" in summary["conclusion"], not sufficient)
                self.assertIn(progress, "\n".join(format_forward_summary_lines(summary)))


class CommittedLedgerTests(unittest.TestCase):
    def test_audited_ledger_reports_each_market_and_leaves_evidence_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_root = _copy_audited_tree(root)
            before = {
                path: sha256(path.read_bytes()).hexdigest()
                for path in root.rglob("*")
                if path.is_file()
            }
            summary = write_p50c_forward_summary(ledger_root)
            written = ledger_root / "forward_prediction_summary.json"
            self.assertEqual(read_json_object(written), summary)
            self.assertEqual(
                {path: sha256(path.read_bytes()).hexdigest() for path in before}, before
            )

            moneyline = summary["market_cohorts"]["moneyline"]
            run_line = summary["market_cohorts"]["run_line"]
            self.assertEqual({"moneyline", "run_line"}, set(summary["market_cohorts"]))
            for cohort, correct, sample, low, high in (
                (summary, 24, 41, "0.4337", "0.7224"),
                (moneyline["R"], 24, 41, "0.4337", "0.7224"),
                (moneyline["F"], 2, 4, "0.1500", "0.8500"),
                (run_line["R"], 25, 42, "0.4449", "0.7296"),
            ):
                self.assertEqual((cohort["correct_count"], cohort["sample_count"]), (correct, sample))
                self.assertEqual(
                    [f"{float(bound):.4f}" for bound in cohort["accuracy_wilson95"]], [low, high]
                )
            self.assertEqual(f"{float(summary['brier_score']):.5f}", "0.23702")
            self.assertEqual(f"{float(summary['log_loss']):.5f}", "0.66699")
            self.assertEqual(summary["all_market_record_count"], 87)
            self.assertEqual(summary["priced_regular_season_moneyline"]["progress"], "0/50")
            # The four postseason games are priced; they must not fill the regular-season count.
            self.assertEqual(len(load_moneyline_quote_matches(ledger_root).keys), 4)

            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                self.assertEqual(
                    run_p50c_prediction_lifecycle.main(
                        ["summary", "--repository-root", str(root)]
                    ),
                    0,
                )
            text = stdout.getvalue()
            for expected in (
                "獨贏例行賽：24/41（58.54%）",
                "獨贏季後賽（F）：2/4（50.00%）",
                "讓分例行賽：25/42（59.52%）",
                "有賽前賠率可比的獨贏例行賽：0/50",
                "所有盤口筆數：87",
            ):
                self.assertIn(expected, text)
            for mixed in ("59.04", "0.590361"):
                self.assertNotIn(mixed, text)
                self.assertNotIn(mixed, written.read_text(encoding="utf-8"))

    def test_quote_source_problems_never_break_the_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_root = _copy_audited_tree(root)
            state = root / QUOTES / "paper_state.json"
            state.write_text("{", encoding="utf-8")
            summary = get_p50c_forward_summary(root)
            self.assertEqual(
                summary["priced_regular_season_moneyline"],
                {
                    "game_count": None,
                    "progress": "UNKNOWN/50",
                    "quote_status": "QUOTE_COMPARISON_FAILED:JSONDecodeError",
                    "required_game_count": 50,
                },
            )
            self.assertEqual(summary["correct_count"], 24)
            for path in (root / QUOTES).rglob("*"):
                if path.is_file():
                    path.unlink()
            self.assertEqual(
                load_moneyline_quote_matches(ledger_root),
                MoneylineQuoteMatches("NO_QUOTE_SOURCE", frozenset()),
            )

    def test_committed_summary_matches_the_committed_ledger(self):
        committed = read_json_object(ROOT / LEDGER / "forward_prediction_summary.json")
        recomputed = get_p50c_forward_summary(ROOT)
        for field in ("schema_version", "market_cohorts", "all_market_record_count"):
            self.assertEqual(committed[field], recomputed[field], field)

    def test_run_line_settle_cli_prints_markets_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _copy_audited_tree(root)
            runs = root / P50C_REPORT_RELATIVE_PATH / "runs"
            run_id = "p50c_run_rl_a6f0aeb2ad39f32ce832ebe70f022ae2"
            results = root / "results.json"
            results.write_text("{}", encoding="utf-8")
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                code = run_run_line_prediction_lifecycle.main(
                    ["settle", "--runs-root", str(runs), "--run-id", run_id,
                     "--results", str(results), "--repo-root", str(root),
                     "--output-dir", str(root / "out")]
                )
            self.assertEqual(code, 0)
            self.assertIn("獨贏例行賽：24/41（58.54%）", stdout.getvalue())
            self.assertIn("讓分例行賽：25/42（59.52%）", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
