"""Closing quotes and closing value on the synthetic 15-game day, plus hand-worked numbers.

Every response is fixed; nothing touches the network or this repository's report tree.
All decision quotes are 1.90 / 1.90, so the no-vig probability at the decision is 0.5.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
import io
import json
from pathlib import Path
import ssl
import unittest
from unittest.mock import patch
from urllib.error import URLError

from match_analysis.application.use_cases.daily_moneyline_capture import (
    DAILY_CAPTURE_RELATIVE_PATH,
)
from match_analysis.application.use_cases.daily_moneyline_closing import (
    CLOSING_RELATIVE_PATH,
    REQUEST_LIMIT,
    capture_closing_quotes,
    closing_value_report,
    format_closing_report_lines,
    official_date,
)
from match_analysis.application.use_cases.moneyline_closing_value import (
    CLOSING_WINDOW_SECONDS,
    closing_time_error,
    closing_value,
    grouped_mean_interval_95,
    summarize_closing_values,
)
from match_analysis.application.use_cases.replay_moneyline_closing_value import (
    HISTORICAL_LABEL,
    format_replay_lines,
    replay_archive_closing_value,
)
from match_analysis.interfaces.cli import run_daily_moneyline_closing
from tests.unit.test_daily_moneyline_slate import (
    CAPTURE_TIME,
    DAY,
    FIRST_PK,
    TEAMS,
    Day,
    SlateTestCase,
)

REPO = Path(__file__).resolve().parents[2]
FIRST_START = datetime(2099, 6, 15, 15, 35, tzinfo=UTC)


def _set_odds(day: Day, index: int, home: str, away: str) -> None:
    """TSL publishes a payout ratio: decimal odds are 1 + pu / pd."""
    row = day.tsl[index]
    odds = {row["hn"]: home, row["an"]: away}
    for side in row["ms"][0]["cs"]:
        side.update(pd="100", pu=str(int(Decimal(odds[side["name"]]) * 100) - 100))


def _even_day() -> Day:
    day = Day()
    for index in range(15):
        _set_odds(day, index, "1.90", "1.90")
    return day


def _pick_away(day: Day) -> None:
    """Give the first home team a weak starter and a losing record."""
    day.games[0]["teams"]["home"]["probablePitcher"]["id"] = 5003
    for game in day.history:
        if game["teams"]["home"]["team"]["id"] == TEAMS[0]["id"]:
            game["teams"]["home"]["score"], game["teams"]["away"]["score"] = 0, 5


# --- What changes between the decision and the closing command, for the first game only. ---


def _odds(home, away):
    return lambda day: _set_odds(day, 0, home, away)


def _one_sided(day):
    del day.tsl[0]["ms"][0]["cs"][0]


def _tsl_drops_game(day):
    del day.tsl[0]


def _tsl_other_team(day):
    """TSL lists another opponent at the same time under the same match id."""
    away, other = day.tsl[0]["an"], TEAMS[29]["zh"]
    day.tsl[0]["an"] = other
    next(s for s in day.tsl[0]["ms"][0]["cs"] if s["name"] == away)["name"] = other


def _tsl_sides_swapped(day):
    row = day.tsl[0]
    row["an"], row["hn"] = row["hn"], row["an"]


def _official_other_team(day):
    day.games[0]["teams"]["away"]["team"] = {
        key: TEAMS[29][key] for key in ("id", "abbreviation", "name")}


def _official_start_moved(day):
    day.games[0]["gameDate"] = "2099-06-15T16:05:00Z"


def _postponed(day):
    day.games[0].update(officialDate="2099-06-17", _listed=DAY,
                        status={"abstractGameState": "Final", "detailedState": "Postponed"})


def _status(abstract, detailed):
    def change(day):
        day.games[0]["status"] = {"abstractGameState": abstract, "detailedState": detailed}
    return change


def _broken_official_row(day):
    del day.games[0]["gameNumber"]


def _unlisted(day):
    del day.games[0]


def _starts_while_reading(day):
    def hook():
        if any("/Pre/1-Games" in url for url in day.requests) and day.now < FIRST_START:
            day.now = FIRST_START
    day.clock_hook = hook


def _tsl_error(error):
    def change(day):
        day.tsl_error = error
    return change


def _schedule_error(day):
    real = day.transport

    def transport(request, timeout):
        if "/schedule" in request.full_url:
            day.requests.append(request.full_url)
            raise URLError("no route to host")
        return real(request, timeout)

    day.transport = transport


MOVED = "0.0263157894736842105263157895"  # 2.00 / (1.80 + 2.00) - 0.5 = 1/38
SCENARIOS = {
    # name: (pick away, change, minutes before start, value, missing reason, requests)
    "moves towards the home pick": (False, _odds("1.80", "2.00"), 15, MOVED, None, 4),
    "moves against the home pick": (False, _odds("2.00", "1.80"), 15, "-" + MOVED, None, 4),
    "moves towards the away pick": (True, _odds("2.00", "1.80"), 15, MOVED, None, 4),
    "moves against the away pick": (True, _odds("1.80", "2.00"), 15, "-" + MOVED, None, 4),
    "price unchanged": (False, _odds("1.90", "1.90"), 15, "0", None, 4),
    "only the vig changed": (False, _odds("1.80", "1.80"), 15, "0", None, 4),
    "warmup is still pregame": (False, _status("Live", "Warmup"), 15, "0", None, 4),
    "delayed start is still pregame": (
        False, _status("Preview", "Delayed Start: Rain"), 15, "0", None, 4),
    "last second": (False, _odds("1.80", "2.00"), Decimal("0.02"), MOVED, None, 4),
    "too early": (False, _odds("1.80", "2.00"), 31, None, "CLOSING_NOT_DUE_YET", 0),
    "already started": (False, _odds("1.80", "2.00"), 0, None, "CLOSING_NEVER_CAPTURED", 0),
    "starts while reading": (
        False, _starts_while_reading, 1, None, "CLOSING_QUOTE_NOT_BEFORE_START", 4),
    "official status in progress": (
        False, _status("Live", "In Progress"), 15, None, "OFFICIAL_STATUS_NOT_PREGAME", 1),
    "one-sided price": (False, _one_sided, 15, None, "QUOTE_MISSING", 4),
    "TSL dropped the game": (False, _tsl_drops_game, 15, None, "QUOTE_MISSING", 4),
    "TSL lists another team": (False, _tsl_other_team, 15, None, "QUOTE_MISSING", 4),
    "TSL swapped home and away": (False, _tsl_sides_swapped, 15, None, "QUOTE_MISSING", 4),
    "official team changed": (
        False, _official_other_team, 15, None, "OFFICIAL_IDENTITY_CHANGED", 1),
    "official start moved": (
        False, _official_start_moved, 15, None, "OFFICIAL_IDENTITY_CHANGED", 1),
    "postponed": (False, _postponed, 15, None, "GAME_POSTPONED_OR_CANCELLED", 1),
    "broken official row": (False, _broken_official_row, 15, None, "SCHEDULE_ROW_INVALID", 1),
    "not in the official schedule": (
        False, _unlisted, 15, None, "GAME_NOT_IN_OFFICIAL_SCHEDULE", 1),
    "TSL timeout": (False, _tsl_error(TimeoutError("timed out")), 15, None, "QUOTE_SOURCE_FAILED", 2),
    "TSL certificate rejected": (
        False, _tsl_error(URLError(ssl.SSLCertVerificationError("self-signed"))), 15, None,
        "QUOTE_SOURCE_CERTIFICATE_FAILED", 2),
    "official schedule failed": (False, _schedule_error, 15, None, "SCHEDULE_SOURCE_FAILED", 1),
}


class ClosingTestCase(SlateTestCase):
    def priced_day(self, change=lambda day: None) -> tuple[Path, Day]:
        """Freeze and price the whole day at even odds, hours before the first start."""
        repo, day = self.new_repo(), _even_day()
        change(day)
        self.assertEqual(self.capture(repo, day)["priced_count"], 15)
        day.requests.clear()
        return repo, day

    def close(self, repo: Path, day: Day, at: datetime | None = None) -> dict:
        if at is not None:
            day.now = at - timedelta(milliseconds=5)  # the clock moves 5 ms on every read
        return capture_closing_quotes(repository_root=repo, target_date=DAY, clock=day.clock,
                                      transport=day.transport)

    def total(self, repo: Path, day: Day) -> dict:
        return closing_value_report(repository_root=repo, clock=day.clock)

    def closing_files(self, repo: Path) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in (repo / CLOSING_RELATIVE_PATH / DAY).glob("*.json")}


class ClosingScenarioTests(ClosingTestCase):
    def test_each_case_gives_the_hand_worked_value_or_its_reason(self) -> None:
        for name, (away, change, minutes, value, reason, requests) in SCENARIOS.items():
            with self.subTest(name):
                repo, day = self.priced_day(_pick_away if away else lambda day: None)
                change(day)
                report = self.close(repo, day, FIRST_START - timedelta(minutes=float(minutes)))
                first = next(g for g in report["games"] if g["game_pk"] == FIRST_PK)
                self.assertEqual(first["selection"], "AWAY" if away else "HOME")
                self.assertEqual(first["closing_reason"], reason, first["detail"])
                if value is None:
                    self.assertIsNone(first["closing_value"])
                else:
                    self.assertAlmostEqual(Decimal(first["closing_value"]), Decimal(value), places=24)
                self.assertEqual(report["newly_recorded_count"], int(value is not None))
                self.assertEqual(len(self.closing_files(repo)), int(value is not None))
                self.assertEqual(
                    report["status"], "BLOCKED" if reason == "SCHEDULE_SOURCE_FAILED" else "COMPLETED")
                self.assertEqual(len(day.requests), requests)
                self.assertLessEqual(len(day.requests), REQUEST_LIMIT)

                # After the start nothing is fetched any more and the reason is still known.
                day.clock_hook = None
                day.requests.clear()
                late = self.close(repo, day, FIRST_START + timedelta(seconds=1))
                first = next(g for g in late["games"] if g["game_pk"] == FIRST_PK)
                self.assertEqual(
                    first["closing_reason"],
                    "CLOSING_NEVER_CAPTURED" if reason == "CLOSING_NOT_DUE_YET" else reason)
                self.assertEqual(day.requests, [])

    def test_one_sided_price_says_why(self) -> None:
        repo, day = self.priced_day()
        del day.tsl[1]["ms"][0]["cs"][0]
        report = self.close(repo, day, FIRST_START + timedelta(minutes=20))  # 16:10 game
        self.assertEqual(report["games"][1]["closing_reason"], "QUOTE_MISSING")
        self.assertIn("two selections", report["games"][1]["detail"])

    def test_doubleheader_closes_each_game_on_its_own(self) -> None:
        def second_game(day):
            game = json.loads(json.dumps(day.games[0]))
            game.update(gamePk=FIRST_PK + 14, gameNumber=2, gameDate="2099-06-15T19:35:00Z")
            day.games[14], day.tsl[14] = game, day._price(game)
            _set_odds(day, 14, "1.90", "1.90")

        repo, day = self.priced_day(second_game)
        _set_odds(day, 0, "1.80", "2.00")
        _set_odds(day, 14, "2.00", "1.80")
        report = self.close(repo, day, FIRST_START - timedelta(minutes=10))
        self.assertEqual(set(self.closing_files(repo)), {f"{FIRST_PK}.json"})
        self.assertEqual(report["newly_recorded_count"], 1)
        # Game one is over and may still be listed; game two is matched by its own start.
        self.close(repo, day, datetime(2099, 6, 15, 19, 25, tzinfo=UTC))
        values = {g["game_pk"]: g["closing_value"] for g in self.total(repo, day)["games"]}
        self.assertTrue(values[FIRST_PK].startswith("0.02631578947368"))
        self.assertTrue(values[FIRST_PK + 14].startswith("-0.02631578947368"))

    def test_game_without_a_decision_quote_is_not_chased(self) -> None:
        repo, day = self.new_repo(), _even_day()
        price = day.tsl.pop(0)
        self.capture(repo, day)
        day.tsl.insert(0, price)
        day.requests.clear()
        report = self.close(repo, day, FIRST_START - timedelta(minutes=10))
        self.assertEqual(report["games"][0]["closing_reason"], "DECISION_QUOTE_MISSING")
        self.assertEqual(day.requests, [])


class ClosingLifecycleTests(ClosingTestCase):
    def test_reruns_keep_the_first_qualified_closing_quote(self) -> None:
        repo, day = self.priced_day()
        _set_odds(day, 0, "1.80", "2.00")
        self.close(repo, day, FIRST_START - timedelta(minutes=20))
        first = self.closing_files(repo)
        self.assertEqual(len(first), 1)
        day.requests.clear()
        _set_odds(day, 0, "1.50", "2.60")
        for minutes in (10, 1, -1):
            again = self.close(repo, day, FIRST_START - timedelta(minutes=minutes))
            self.assertEqual((again["closing_count"], again["newly_recorded_count"]), (1, 0))
        self.assertEqual(self.closing_files(repo), first)
        self.assertEqual(day.requests, [])  # the second game is not due before 15:40

    def test_failed_attempt_is_retried_until_the_start(self) -> None:
        repo, day = self.priced_day()
        day.tsl_error = TimeoutError("timed out")
        self.assertEqual(
            self.close(repo, day, FIRST_START - timedelta(minutes=20))["newly_recorded_count"], 0)
        day.tsl_error = None
        self.assertEqual(
            self.close(repo, day, FIRST_START - timedelta(minutes=5))["newly_recorded_count"], 1)

    def test_two_commands_at_once_record_one_closing_quote(self) -> None:
        repo, day = self.priced_day()
        _set_odds(day, 0, "1.80", "2.00")
        inner = {}
        real = day.transport

        def transport(request, timeout):
            raw = real(request, timeout)
            if "/Pre/1-Games" in request.full_url and not inner:
                inner["running"] = True
                _set_odds(day, 0, "2.00", "1.80")
                inner.update(self.close(repo, day))
                inner["files"] = self.closing_files(repo)
            return raw

        day.transport = transport
        outer = self.close(repo, day, FIRST_START - timedelta(minutes=10))
        self.assertEqual((inner["newly_recorded_count"], outer["newly_recorded_count"]), (1, 0))
        self.assertEqual(outer["closing_count"], 1)
        self.assertEqual(self.closing_files(repo), inner["files"])

    def test_damaged_or_late_record_is_reported_and_never_replaced(self) -> None:
        repo, day = self.priced_day()
        self.close(repo, day, FIRST_START - timedelta(minutes=20))
        path = repo / CLOSING_RELATIVE_PATH / DAY / f"{FIRST_PK}.json"
        good = json.loads(path.read_text())
        late = json.loads(json.dumps(good))
        late["quote"]["observed_at_utc"] = "2099-06-15T15:35:00Z"
        early = json.loads(json.dumps(good))
        early["quote"]["observed_at_utc"] = "2099-06-15T15:04:59Z"
        other = {**good, "decision_snapshot_identity": "0" * 64}
        for name, content in {
            "damaged": "{", "after the start": json.dumps(late), "too early": json.dumps(early),
            "another decision": json.dumps(other), "no quote": json.dumps({**good, "quote": None}),
        }.items():
            with self.subTest(name):
                path.write_text(content)
                day.requests.clear()
                report = self.close(repo, day, FIRST_START - timedelta(minutes=10))
                self.assertEqual(report["games"][0]["closing_reason"], "CLOSING_RECORD_INVALID")
                self.assertEqual(path.read_text(), content)
                self.assertEqual(day.requests, [])
                self.assertEqual(self.total(repo, day)["summary"]["game_count"], 0)

    def test_closing_quotes_change_no_existing_record_and_no_progress(self) -> None:
        settled = {}
        for with_closing in (False, True):
            repo, day = self.priced_day()
            before = {p: p.read_bytes() for p in repo.rglob("*") if p.is_file()}
            if with_closing:
                for index in range(15):
                    # A price that would flip paper selections if x/50 ever read it.
                    _set_odds(day, index, "1.10", "6.00")
                moment = FIRST_START - timedelta(minutes=20)
                for _ in range(30):
                    self.close(repo, day, moment)
                    moment += timedelta(minutes=20)
                self.assertEqual(self.total(repo, day)["summary"]["game_count"], 15)
                self.assertEqual({p: p.read_bytes() for p in before}, before)
                added = {p for p in repo.rglob("*") if p.is_file()} - set(before)
                self.assertTrue(all(p.is_relative_to(repo / CLOSING_RELATIVE_PATH) for p in added))
            day.finish()
            report = self.settle(repo, day)
            settled[with_closing] = report["priced_regular_season_moneyline"]
        self.assertEqual(settled[True], settled[False])
        self.assertEqual(settled[True]["progress"], "15/50")

    def test_report_counts_only_dates_of_the_daily_command(self) -> None:
        repo, day = self.new_repo(with_existing_records=True), _even_day()
        self.assertEqual(self.total(repo, day)["frozen_count"], 0)
        self.capture(repo, day)
        _set_odds(day, 0, "1.80", "2.00")
        self.close(repo, day, FIRST_START - timedelta(minutes=10))
        report = self.total(repo, day)
        self.assertEqual(report["frozen_count"], 15)
        self.assertEqual(report["missing_reasons"], {"CLOSING_NOT_DUE_YET": 14})
        self.assertEqual(report["summary"]["status"], "INSUFFICIENT_SAMPLE")
        text = "\n".join(format_closing_report_lines(report))
        self.assertIn("還不能下結論", text)
        self.assertIn("只有 1 天，算不出來", text)
        self.assertIn("收盤價值不等於獲利", text)

    def test_default_date_is_the_us_date_and_the_clock_must_be_aware(self) -> None:
        for moment, expected in (
            ("2099-06-15T15:40:00+00:00", "2099-06-15"),  # 23:40 in Taipei
            ("2099-06-16T02:10:00+00:00", "2099-06-15"),  # 10:10 next morning in Taipei
            ("2099-06-16T04:00:00+00:00", "2099-06-16"),  # noon in Taipei
        ):
            with self.subTest(moment):
                self.assertEqual(official_date(datetime.fromisoformat(moment)).isoformat(), expected)
        with self.assertRaisesRegex(ValueError, "MUST_BE_AWARE"):
            capture_closing_quotes(repository_root=self.new_repo(), clock=lambda: datetime(2099, 6, 15))


class ClosingValueMathTests(unittest.TestCase):
    def test_time_rule_boundaries(self) -> None:
        def at(seconds):
            return FIRST_START - timedelta(seconds=seconds)

        decided = CAPTURE_TIME
        for seconds, expected in (
            (CLOSING_WINDOW_SECONDS + 1, "CLOSING_QUOTE_TOO_EARLY"),
            (CLOSING_WINDOW_SECONDS, None),
            (1, None),
            (0, "CLOSING_QUOTE_NOT_BEFORE_START"),
            (-1, "CLOSING_QUOTE_NOT_BEFORE_START"),
        ):
            with self.subTest(seconds):
                self.assertEqual(
                    closing_time_error(at(seconds), start=FIRST_START, decision_observed=decided), expected)
        self.assertEqual(
            closing_time_error(at(60), start=FIRST_START, decision_observed=at(60)),
            "CLOSING_QUOTE_NOT_AFTER_DECISION")

    def test_both_sides_are_opposite_and_bad_input_is_refused(self) -> None:
        # 1.60 / 2.40: home 2.40 / 4.00 = 0.60. 1.50 / 3.00: home 3.00 / 4.50 = 0.666...
        prices = (Decimal("1.60"), Decimal("2.40")), (Decimal("1.50"), Decimal("3.00"))
        self.assertAlmostEqual(closing_value("HOME", *prices), Decimal(1) / 15, places=24)
        self.assertAlmostEqual(closing_value("AWAY", *prices), Decimal(-1) / 15, places=24)
        with self.assertRaises(ValueError):
            closing_value("DRAW", *prices)
        with self.assertRaises(ValueError):
            closing_value("HOME", (Decimal(1), Decimal(2)), prices[1])

    @staticmethod
    def rows(by_date):
        return [{"official_date": f"2099-06-{day:02d}", "game_pk": 100 * day + n,
                 "closing_value": Decimal(value)}
                for day, values in enumerate(by_date, 1) for n, value in enumerate(values)]

    def test_summary_matches_hand_worked_numbers(self) -> None:
        summary = summarize_closing_values(self.rows([["0.04", "-0.01"], ["0.00", "0.01"]]))
        self.assertEqual((summary["mean"], summary["median"]), ("0.010000", "0.005000"))
        self.assertEqual(
            (summary["positive_count"], summary["unchanged_count"], summary["negative_count"]), (2, 1, 1))
        self.assertEqual(summary["positive_rate"], "0.500000")
        # Two dates resample to means 0.005, 0.010 or 0.015 only.
        self.assertEqual(summary["mean_interval_95"], ["0.005000", "0.015000"])
        self.assertFalse(summary["is_profit"])
        empty = summarize_closing_values([])
        self.assertEqual((empty["game_count"], empty["mean"], empty["status"]),
                         (0, None, "INSUFFICIENT_SAMPLE"))

    def test_verdict_needs_both_games_and_dates(self) -> None:
        up, flat = ["0.02"] * 5, ["0.02", "-0.02", "0.02", "-0.02", "0"]
        for name, by_date, expected in (
            ("49 games", [up] * 9 + [up[:4]], "INSUFFICIENT_SAMPLE"),
            ("many games on 9 dates", [up * 3] * 9, "INSUFFICIENT_SAMPLE"),
            ("50 games on 10 dates", [up] * 10, "INTERVAL_ABOVE_ZERO"),
            ("all against", [["-0.02"] * 5] * 10, "INTERVAL_BELOW_ZERO"),
            ("no direction", [flat] * 10, "INTERVAL_INCLUDES_ZERO"),
        ):
            with self.subTest(name):
                self.assertEqual(summarize_closing_values(self.rows(by_date))["status"], expected)

    def test_interval_is_repeatable_and_wider_when_a_date_moves_together(self) -> None:
        # Six dates up, six dates down; all ten games of a date share one direction.
        days = [[Decimal("0.02") if day % 2 else Decimal("-0.02")] * 10 for day in range(12)]
        by_date = grouped_mean_interval_95(days)
        self.assertEqual(by_date, grouped_mean_interval_95(days))
        by_game = grouped_mean_interval_95([[value] for day in days for value in day])
        # Standard errors: 0.02 / sqrt(12) by date against 0.02 / sqrt(120) by game.
        self.assertGreater(by_date[1] - by_date[0], 2.5 * (by_game[1] - by_game[0]))
        self.assertIsNone(grouped_mean_interval_95([[Decimal("0.02")] * 15]))


class HistoricalReplayTests(unittest.TestCase):
    def test_archive_replay_is_labelled_and_matches_a_hand_worked_game(self) -> None:
        report = replay_archive_closing_value(REPO)
        self.assertEqual((report["label"], report["model_used"]), (HISTORICAL_LABEL, False))
        self.assertEqual(report["summary"]["status"], HISTORICAL_LABEL)
        self.assertEqual(report["archived_game_count"], 426)
        self.assertEqual(
            report["missing_reasons"], {"CLOSING_QUOTE_TOO_EARLY": 292, "ONLY_ONE_QUOTE_TIME": 82})
        self.assertEqual((report["summary"]["game_count"], report["summary"]["date_count"]), (52, 19))
        # Baltimore at home: 1.70 / 1.80 at 15:32 UTC, then 1.71 / 1.79 at 16:07, start 16:35.
        baltimore = next(g for g in report["games"] if g["game_pk"] == 824855)
        self.assertAlmostEqual(
            Decimal(baltimore["closing_value"]), Decimal("1.79") / Decimal("3.50")
            - Decimal("1.80") / Decimal("3.50"), places=24)
        text = "\n".join(format_replay_lines(report))
        self.assertIn("歷史驗證（不是前瞻成績", text)
        self.assertIn("收盤價值不等於獲利", text)


class ClosingCliTests(ClosingTestCase):
    def run_cli(self, day: Day, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        module = run_daily_moneyline_closing
        with (
            patch.object(module, "capture_closing_quotes",
                         partial(capture_closing_quotes, clock=day.clock, transport=day.transport)),
            patch.object(module, "closing_value_report", partial(closing_value_report, clock=day.clock)),
            redirect_stdout(out), redirect_stderr(err),
        ):
            code = module.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_command_prints_the_date_and_the_running_total(self) -> None:
        repo, day = self.priced_day()
        _set_odds(day, 0, "1.80", "2.00")
        day.now = FIRST_START - timedelta(minutes=10)
        root = ("--repository-root", str(repo))
        code, out, _ = self.run_cli(day, *root)
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [
            "2099-06-15（MLB 官方日期）已凍結：15 場",
            "有收盤賠率：1 場（這次新增 1）",
            "沒有收盤賠率：14 場（還沒到開賽前 30 分鐘 14）",
            "",
            "累計已凍結：15 場",
            "沒有收盤賠率：14 場（還沒到開賽前 30 分鐘 14）",
            "收盤價值：1 場、1 天",
            "平均 +2.63、中位數 +2.63 個百分點（去水後機率，收盤減決策當下）",
            "平均的 95% 區間：只有 1 天，算不出來",
            "正值 1 場（100.0%）、不變 0 場、負值 0 場",
            "還不能下結論（至少要 50 場、10 天）",
            "收盤價值不等於獲利，也不計入 x/50。",
        ])
        day.requests.clear()
        code, out, _ = self.run_cli(day, *root, "--report-only", "--json")
        self.assertEqual((code, json.loads(out)["total"]["summary"]["game_count"]), (0, 1))
        self.assertEqual(day.requests, [])

    def test_failures_return_nonzero_and_an_empty_date_does_not(self) -> None:
        repo, day = self.priced_day()
        root = ("--repository-root", str(repo))
        code, out, _ = self.run_cli(day, *root, "--date", "2099-06-20")
        self.assertEqual((code, "沒有已凍結" in out), (0, True))
        self.assertEqual(self.run_cli(day, *root, "--date", "tomorrow")[0], 1)
        _schedule_error(day)
        day.now = FIRST_START - timedelta(minutes=10)
        code, out, _ = self.run_cli(day, *root)
        self.assertEqual(code, 1)
        self.assertIn("沒有完成：URLError", out)
        self.assertFalse(list((repo / DAILY_CAPTURE_RELATIVE_PATH).rglob("closing*")))


if __name__ == "__main__":
    unittest.main()
