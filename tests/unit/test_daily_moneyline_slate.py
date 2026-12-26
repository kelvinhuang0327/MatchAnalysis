"""One synthetic 15-game day through capture, pairing, settlement and x/50.

Every response is built here; nothing touches the network or this repository's
own report tree. The year is far ahead so that a copy of the real records can
never already contain this date.
"""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from functools import partial
import io
import json
from pathlib import Path
import shutil
import ssl
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse

from match_analysis.application.use_cases.daily_moneyline_capture import (
    DAILY_CAPTURE_RELATIVE_PATH,
    capture_daily_slate,
    daily_request_limit,
    format_daily_lines,
)
from match_analysis.application.use_cases.daily_moneyline_settlement import (
    format_settlement_lines,
    settle_daily_slate,
)
from match_analysis.application.use_cases.generate_tsl_moneyline_edge_batch import (
    TSL_TO_MLB_TEAM_ABBREVIATION,
)
from match_analysis.application.use_cases.p52a_daily_prediction_freeze import (
    execute_daily_moneyline_prediction_freeze,
)
from match_analysis.infrastructure.sources.tsl_moneyline_acquisition import MLB_ZH_TO_TSL_CODE
from match_analysis.interfaces.cli import run_daily_moneyline_capture, run_daily_moneyline_settlement

REPO = Path(__file__).resolve().parents[2]
DAY = "2099-06-15"
CAPTURE_TIME = datetime(2099, 6, 15, 12, tzinfo=UTC)  # 20:00 in Taipei
SETTLE_TIME = datetime(2099, 6, 16, 7, tzinfo=UTC)
RUNS = Path("report/p50c_prospective_prediction_shadow_ledger/runs")
LEDGER = Path("report/p50c_prospective_prediction_shadow_ledger/ledger/prediction_forward_ledger.jsonl")
FIRST_PK = 900001


def _teams() -> list[dict]:
    names = {}
    for zh, code in MLB_ZH_TO_TSL_CODE.items():
        names.setdefault(TSL_TO_MLB_TEAM_ABBREVIATION[code], zh)
    return [
        {"id": 100 + index, "abbreviation": abbreviation, "name": f"Team {abbreviation}", "zh": zh}
        for index, (abbreviation, zh) in enumerate(sorted(names.items()))
    ]


TEAMS = _teams()


def _side(team: dict, **extra) -> dict:
    return {"team": {key: team[key] for key in ("id", "abbreviation", "name")}, **extra}


def _utc(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class Day:
    """Fixed MLB and TSL responses for one date, with a clock that moves on every read."""

    def __init__(self) -> None:
        self.now = CAPTURE_TIME
        self.requests: list[str] = []
        self.clock_hook = None
        self.tsl_error: BaseException | None = None
        self.starts = Counter()  # starter id -> prior starts; 5 unless set
        self.broken_starters: set[int] = set()
        self.history = [
            {
                "gamePk": 800000 + day * 100 + pair,
                "gameNumber": 1,
                "gameType": "R",
                "officialDate": f"2099-06-{day:02d}",
                "gameDate": f"2099-06-{day:02d}T20:05:00Z",
                "status": {"abstractGameState": "Final", "detailedState": "Final"},
                "teams": {
                    "home": _side(TEAMS[2 * pair], score=4 + (day + pair) % 3),
                    "away": _side(TEAMS[2 * pair + 1], score=5),
                }
                if (day + pair) % 3 != 1
                else {
                    "home": _side(TEAMS[2 * pair], score=6),
                    "away": _side(TEAMS[2 * pair + 1], score=2),
                },
            }
            for day in range(1, 14)
            for pair in range(15)
        ]
        # The first game is still on the same Taipei date; the rest are on the next one.
        first = datetime(2099, 6, 15, 15, 35, tzinfo=UTC)
        self.games = [self._game(i, first + timedelta(minutes=35 * i)) for i in range(15)]
        self.tsl = [self._price(game) for game in self.games]

    @staticmethod
    def _game(index: int, start: datetime) -> dict:
        return {
            "gamePk": FIRST_PK + index,
            "gameNumber": 1,
            "gameType": "R",
            "officialDate": DAY,
            "gameDate": _utc(start),
            "status": {"abstractGameState": "Preview", "detailedState": "Scheduled"},
            "teams": {
                "home": _side(TEAMS[2 * index], probablePitcher={"id": 5000 + 2 * index, "fullName": "H"}),
                "away": _side(TEAMS[2 * index + 1], probablePitcher={"id": 5001 + 2 * index, "fullName": "A"}),
            },
        }

    @staticmethod
    def _price(game: dict) -> dict:
        names = {team["id"]: team["zh"] for team in TEAMS}
        home = names[game["teams"]["home"]["team"]["id"]]
        away = names[game["teams"]["away"]["team"]["id"]]
        return {
            "id": f"tsl-{game['gamePk']}", "an": away, "hn": home, "kt": game["gameDate"], "san": "BSB",
            "ms": [{"name": "不讓分", "cs": [{"name": away, "pd": "1", "pu": "1"},
                                          {"name": home, "pd": "10", "pu": "9"}]}],
        }

    def clock(self) -> datetime:
        self.now += timedelta(milliseconds=5)
        if self.clock_hook:
            self.clock_hook()
        return self.now

    def finish(self) -> None:
        self.now = SETTLE_TIME
        for game in self.games:
            if game["status"]["abstractGameState"] == "Preview":
                game["status"] = {"abstractGameState": "Final", "detailedState": "Final"}
                game["teams"]["home"]["score"] = 5
                game["teams"]["away"]["score"] = 3

    def transport(self, request, timeout) -> bytes:
        url = request.full_url
        self.requests.append(url)
        parsed = urlparse(url)
        if "sportslottery" in url:
            if self.tsl_error:
                raise self.tsl_error
            if url.endswith("Sports.zh.json"):
                return b'[{"abb":"BSB","id":"1"}]'
            return json.dumps(self.tsl if "/Pre/" in url else []).encode()
        if parsed.path.endswith("/schedule"):
            query = parse_qs(parsed.query)
            games = [dict(g) for g in self.games]
            if query["startDate"] != query["endDate"]:
                games = self.history + games
            by_date: dict[str, list] = {}
            for game in games:
                by_date.setdefault(game.pop("_listed", None) or game.get("officialDate") or DAY, []).append(game)
            return json.dumps({"dates": [{"date": d, "games": g} for d, g in sorted(by_date.items())]}).encode()
        starter = int(parsed.path.split("/")[-2])
        split = {"gameType": "R", "stat": {"gamesStarted": 1, "outs": 18, "earnedRuns": starter % 4}}
        if starter in self.broken_starters:
            split.pop("gameType")
        starts = self.starts.get(starter, 5)
        return json.dumps(
            {"stats": [{"splits": [{**split, "date": f"2099-05-{n + 1:02d}"} for n in range(starts)]}]}
        ).encode()


class SlateTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def new_repo(self, *, with_existing_records: bool = False) -> Path:
        repo = Path(tempfile.mkdtemp(dir=self.root))
        files = ["report/p22b_moneyline_challenger/model_artifact.json",
                 "report/moneyline_paper_decision_v1/paper_state.json"]
        for name in files:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / name, repo / name)
        if with_existing_records:
            for name in ("p50c_prospective_prediction_shadow_ledger", "moneyline_paper_decision_v1"):
                shutil.copytree(REPO / "report" / name, repo / "report" / name, dirs_exist_ok=True)
        return repo

    def capture(self, repo: Path, day: Day) -> dict:
        return capture_daily_slate(repository_root=repo, target_date=DAY, clock=day.clock,
                                   transport=day.transport)

    def settle(self, repo: Path, day: Day) -> dict:
        return settle_daily_slate(repository_root=repo, target_date=DAY, clock=day.clock,
                                  transport=day.transport)

    def ledger_count(self, repo: Path) -> int:
        path = repo / LEDGER
        return len(path.read_text().splitlines()) if path.exists() else 0


# --- Scenario table: each entry changes one thing about an otherwise normal day. ---


def _no_price(day):
    del day.tsl[3]


def _one_sided_price(day):
    del day.tsl[3]["ms"][0]["cs"][0]


def _stale_last_quote(day):
    """Decisions are sequential, so only the last game waits past 120 seconds."""
    calls = {"n": 0}

    def hook():
        if sum("sportslottery" in url for url in day.requests) == 3:
            calls["n"] += 1
            if calls["n"] == 3 + 15:  # received, persisted, observed, then 15 decisions
                day.now += timedelta(seconds=121)

    day.clock_hook = hook


def _already_started(day):
    day.games[0]["gameDate"] = _utc(CAPTURE_TIME - timedelta(minutes=30))
    day.games[0]["status"] = {"abstractGameState": "Live", "detailedState": "In Progress"}


def _started_while_running(day):
    """The game passes the freeze but starts before its pairing decision."""
    start = datetime.fromisoformat(day.games[0]["gameDate"])

    def hook():
        if any("sportslottery" in url for url in day.requests) and day.now < start:
            day.now = start + timedelta(seconds=1)

    day.clock_hook = hook


def _starter_not_announced(day):
    del day.games[4]["teams"]["away"]["probablePitcher"]


def _starter_with_one_start(day):
    day.starts[5008] = 1


def _team_below_ten_games(day):
    team = TEAMS[10]["id"]
    day.history = [g for g in day.history
                   if g["teams"]["home"]["team"]["id"] != team or g["officialDate"] > "2099-06-04"]


def _doubleheader(minutes):
    def change(day):
        second = json.loads(json.dumps(day.games[13]))
        second.update(gamePk=FIRST_PK + 14, gameNumber=2, gameDate=_utc(
            datetime.fromisoformat(day.games[13]["gameDate"]) + timedelta(minutes=minutes)))
        day.games[14] = second
        day.tsl[14] = day._price(second)
    return change


def _postponed(day):
    # MLB marks a postponed game Final and moves officialDate to the make-up date.
    day.games[6].update(officialDate="2099-06-17", _listed=DAY,
                        status={"abstractGameState": "Final", "detailedState": "Postponed"})


def _makeup_game_listed_twice(day):
    old = json.loads(json.dumps(day.games[6]))
    old.update(_listed="2099-06-13", gameDate="2099-06-13T17:05:00Z",
               status={"abstractGameState": "Final", "detailedState": "Postponed"})
    day.history.append(old)


def _broken_game_row(day):
    del day.games[7]["gameNumber"]


def _broken_history_row(day):
    day.history[-1]["gameDate"] = "not-a-time"  # affects the two teams of the last pair only


def _broken_starter_log(day):
    day.broken_starters.add(5016)


def _source_error(error):
    def change(day):
        day.tsl_error = error
    return change


def _postseason_game(day):
    day.games[9]["gameType"] = "D"


SCENARIOS = {
    # name: (change, games, frozen, priced, excluded reasons, quote reasons)
    "normal": (lambda day: None, 15, 15, 15, {}, {}),
    "missing price": (_no_price, 15, 15, 14, {}, {"QUOTE_MISSING": 1}),
    "one-sided price": (_one_sided_price, 15, 15, 14, {}, {"QUOTE_MISSING": 1}),
    "stale quote": (_stale_last_quote, 15, 15, 14, {}, {"QUOTE_STALE_BEFORE_START": 1}),
    "already started": (_already_started, 15, 14, 14, {"GAME_ALREADY_STARTED_OR_PAST_CUTOFF": 1}, {}),
    "started while running": (
        _started_while_running, 15, 15, 14, {}, {"FREEZE_OR_DECISION_NOT_PREGAME": 1}),
    "starter not announced": (
        _starter_not_announced, 15, 14, 14, {"OFFICIAL_STARTER_IDENTITY_UNAVAILABLE": 1}, {}),
    "starter with one start": (
        _starter_with_one_start, 15, 14, 14, {"INSUFFICIENT_SAME_SEASON_STARTER_HISTORY": 1}, {}),
    "team below ten games": (
        _team_below_ten_games, 15, 14, 14, {"INSUFFICIENT_RECENT_GAMES_HISTORY": 1}, {}),
    "doubleheader": (_doubleheader(240), 15, 15, 15, {}, {}),
    "doubleheader too close to tell apart": (
        _doubleheader(30), 15, 15, 13, {}, {"QUOTE_OFFICIAL_CROSSWALK_AMBIGUOUS": 2}),
    "postponed": (_postponed, 15, 14, 14, {"GAME_POSTPONED_OR_CANCELLED": 1}, {}),
    "make-up game listed twice": (_makeup_game_listed_twice, 15, 15, 15, {}, {}),
    "broken game row": (_broken_game_row, 15, 14, 14, {"SCHEDULE_ROW_INVALID": 1}, {}),
    "broken history row": (_broken_history_row, 15, 14, 14, {"TEAM_SCHEDULE_ROW_INVALID": 1}, {}),
    "broken starter log": (_broken_starter_log, 15, 14, 14, {"STARTER_SOURCE_FAILED": 1}, {}),
    "quote certificate rejected": (
        _source_error(URLError(ssl.SSLCertVerificationError("self-signed certificate"))),
        15, 15, 0, {}, {"QUOTE_SOURCE_CERTIFICATE_FAILED": 15}),
    "quote certificate rejected by system curl": (
        _source_error(subprocess.CalledProcessError(60, ["curl"], stderr=b"SSL certificate problem")),
        15, 15, 0, {}, {"QUOTE_SOURCE_CERTIFICATE_FAILED": 15}),
    "quote source timeout": (
        _source_error(TimeoutError("timed out")), 15, 15, 0, {}, {"QUOTE_SOURCE_FAILED": 15}),
    "postseason game": (_postseason_game, 14, 14, 14, {}, {}),
}


class DailySlateScenarioTests(SlateTestCase):
    def test_progress_grows_by_exactly_the_priced_games(self) -> None:
        for name, (change, games, frozen, priced, excluded, unpriced) in SCENARIOS.items():
            with self.subTest(name):
                repo, day = self.new_repo(), Day()
                change(day)
                captured = self.capture(repo, day)
                self.assertEqual(captured["status"], "COMPLETED", captured["error"])
                self.assertEqual(
                    (captured["game_count"], captured["frozen_count"], captured["priced_count"]),
                    (games, frozen, priced), captured["games"])
                self.assertEqual(captured["excluded_reasons"], excluded)
                self.assertEqual(captured["quote_reasons"], unpriced)
                self.assertEqual(captured["priced_regular_season_moneyline"]["progress"], "0/50")
                self.assertLessEqual(len(day.requests), captured["request_limit"])
                self.assertEqual(captured["request_limit"], daily_request_limit(
                    games - (name == "broken game row")))
                self.assertEqual(len(day.requests), len(set(day.requests)))

                day.clock_hook = None
                day.finish()
                settled = self.settle(repo, day)
                self.assertEqual(settled["status"], "COMPLETED", settled["error"])
                self.assertEqual(settled["settled_count"], frozen, settled["games"])
                self.assertEqual(settled["settled_priced_count"], priced)
                self.assertEqual(
                    settled["priced_regular_season_moneyline"]["progress"], f"{priced}/50")
                self.assertEqual(self.ledger_count(repo), frozen)


class DailySlateLifecycleTests(SlateTestCase):
    def test_same_day_rerun_and_resettlement_add_no_sample(self) -> None:
        repo, day = self.new_repo(), Day()
        first = self.capture(repo, day)
        self.assertEqual(first["request_count"], 1 + 30 + 3)
        frozen_files = {p: p.read_bytes() for p in (repo / RUNS).rglob("*") if p.is_file()}
        day.now += timedelta(minutes=10)
        day.requests.clear()
        again = self.capture(repo, day)
        self.assertEqual(
            (again["frozen_count"], again["newly_frozen_count"], again["priced_count"]), (15, 0, 15))
        self.assertEqual(len(day.requests), 1)
        self.assertEqual(
            frozen_files, {p: p.read_bytes() for p in (repo / RUNS).rglob("*") if p.is_file()})
        quotes = sorted((repo / DAILY_CAPTURE_RELATIVE_PATH / DAY).glob("*/quote_snapshots.jsonl"))
        self.assertEqual([len(p.read_text().splitlines()) for p in quotes], [15])

        day.finish()
        self.assertEqual(self.settle(repo, day)["newly_settled_count"], 15)
        ledger = (repo / LEDGER).read_bytes()
        repeated = self.settle(repo, day)
        self.assertEqual((repeated["newly_settled_count"], repeated["settled_count"]), (0, 15))
        self.assertEqual(repeated["priced_regular_season_moneyline"]["progress"], "15/50")
        self.assertEqual((repo / LEDGER).read_bytes(), ledger)

    def test_rerun_fills_in_only_what_was_missing(self) -> None:
        repo, day = self.new_repo(), Day()
        day.tsl_error = URLError(ssl.SSLCertVerificationError("bad chain"))
        starter = day.games[4]["teams"]["away"].pop("probablePitcher")
        first = self.capture(repo, day)
        self.assertEqual((first["frozen_count"], first["priced_count"]), (14, 0))
        self.assertIn("SSLCertVerificationError", " ".join(str(g["detail"]) for g in first["games"]))

        day.tsl_error = None
        day.games[4]["teams"]["away"]["probablePitcher"] = starter
        day.now += timedelta(minutes=10)
        second = self.capture(repo, day)
        self.assertEqual(
            (second["frozen_count"], second["newly_frozen_count"], second["priced_count"]), (15, 1, 15))
        day.finish()
        self.assertEqual(
            self.settle(repo, day)["priced_regular_season_moneyline"]["progress"], "15/50")

    def test_late_rerun_keeps_the_pregame_reasons(self) -> None:
        repo, day = self.new_repo(), Day()
        _no_price(day)
        _starter_not_announced(day)
        self.capture(repo, day)
        day.now = SETTLE_TIME - timedelta(hours=1)
        late = self.capture(repo, day)
        self.assertEqual((late["frozen_count"], late["priced_count"]), (14, 13))
        self.assertEqual(late["excluded_reasons"], {"OFFICIAL_STARTER_IDENTITY_UNAVAILABLE": 1})
        self.assertEqual(late["quote_reasons"], {"QUOTE_MISSING": 1})

    def test_interrupted_capture_is_recovered_from_disk(self) -> None:
        repo, day = self.new_repo(), Day()
        first = self.capture(repo, day)
        batch = repo / DAILY_CAPTURE_RELATIVE_PATH / DAY
        for path in batch.glob("*/capture_report.json"):
            path.unlink()
        day.now += timedelta(minutes=5)
        again = self.capture(repo, day)
        self.assertEqual((again["newly_frozen_count"], again["priced_count"]), (0, first["priced_count"]))
        for path in batch.glob("*/capture_report.json"):
            path.unlink()
        day.finish()
        settled = self.settle(repo, day)
        self.assertFalse(settled["capture_report_found"])
        self.assertEqual(settled["settled_priced_count"], 15)
        self.assertEqual(settled["priced_regular_season_moneyline"]["progress"], "15/50")

    def test_postponed_unfinished_and_broken_results_stay_pending(self) -> None:
        repo, day = self.new_repo(), Day()
        self.capture(repo, day)
        day.finish()
        _postponed(day)
        day.games[2]["status"] = {"abstractGameState": "Live", "detailedState": "In Progress"}
        del day.games[3]["teams"]["home"]["score"]
        del day.games[5]["status"]
        del day.games[8]
        report = self.settle(repo, day)
        self.assertEqual(report["settled_priced_count"], 10)
        self.assertEqual(report["pending_reasons"], {
            "FINAL_RESULT_INVALID": 2, "GAME_POSTPONED_OR_CANCELLED": 1,
            "NOT_FINAL": 1, "NOT_IN_OFFICIAL_RESULTS": 1})
        self.assertEqual(report["priced_regular_season_moneyline"]["progress"], "10/50")
        self.assertIn("延賽或取消 1", "\n".join(format_settlement_lines(report)))
        # The unfinished game counts once it is final; a later correction never rewrites it.
        day.games[2]["status"] = {"abstractGameState": "Final", "detailedState": "Final"}
        day.games[0]["teams"]["home"]["score"] = 1
        later = self.settle(repo, day)
        self.assertEqual(later["newly_settled_count"], 1)
        self.assertEqual(later["priced_regular_season_moneyline"]["progress"], "11/50")
        self.assertEqual(len(later["settlement_failures"]), 1)

    def test_postseason_day_freezes_and_requests_nothing_else(self) -> None:
        repo, day = self.new_repo(), Day()
        for game in day.games:
            game["gameType"] = "F"
        report = self.capture(repo, day)
        self.assertEqual((report["game_count"], report["non_regular_season_game_count"]), (0, 15))
        self.assertEqual(len(day.requests), 1)
        self.assertFalse((repo / RUNS).exists())
        day.finish()
        self.assertEqual(self.settle(repo, day)["status"], "NO_FROZEN_PREDICTIONS")
        self.assertEqual(len(day.requests), 1)

    def test_game_already_frozen_by_p52a_is_not_sampled_twice(self) -> None:
        repo, day = self.new_repo(), Day()
        # P52A freezes the whole slate in one run without stored source receipts.
        execute_daily_moneyline_prediction_freeze(
            target_date=DAY, as_of_utc=CAPTURE_TIME - timedelta(hours=1), repository_root=repo,
            opener=lambda request, timeout: day.transport(request, timeout))
        day.requests.clear()
        report = self.capture(repo, day)
        self.assertEqual((report["frozen_count"], report["newly_frozen_count"]), (15, 0))
        self.assertEqual(report["quote_reasons"], {"MODEL_CAPTURE_EVIDENCE_MISSING": 15})
        self.assertEqual(len(list((repo / RUNS).iterdir())), 1)
        day.finish()
        self.assertEqual(self.settle(repo, day)["settled_count"], 15)
        self.assertEqual(self.ledger_count(repo), 15)

    def test_two_runs_with_the_same_game_settle_one_sample(self) -> None:
        repo, day = self.new_repo(), Day()
        self.capture(repo, day)
        execute_daily_moneyline_prediction_freeze(
            target_date=DAY, as_of_utc=CAPTURE_TIME + timedelta(hours=1), repository_root=repo,
            opener=lambda request, timeout: day.transport(request, timeout))
        day.finish()
        report = self.settle(repo, day)
        self.assertEqual((report["settled_count"], self.ledger_count(repo)), (15, 15))
        self.assertEqual(report["priced_regular_season_moneyline"]["progress"], "15/50")

    def test_schedule_source_failure_leaves_a_readable_report(self) -> None:
        repo, day = self.new_repo(), Day()

        def broken(request, timeout):
            raise URLError("no route to host")

        report = capture_daily_slate(repository_root=repo, target_date=DAY, clock=day.clock, transport=broken)
        self.assertEqual((report["status"], report["frozen_count"]), ("BLOCKED", 0))
        self.assertIn("no route to host", "\n".join(format_daily_lines(report)))
        self.assertEqual(self.capture(repo, day)["priced_count"], 15)
        day.finish()
        failed = settle_daily_slate(repository_root=repo, target_date=DAY, clock=day.clock, transport=broken)
        self.assertEqual((failed["status"], failed["settled_count"]), ("BLOCKED", 0))
        self.assertEqual(failed["pending_reasons"], {"RESULT_SOURCE_FAILED": 15})
        self.assertEqual(self.settle(repo, day)["settled_count"], 15)

    def test_existing_records_are_only_appended_to(self) -> None:
        repo, day = self.new_repo(with_existing_records=True), Day()
        before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
        captured = self.capture(repo, day)
        self.assertEqual(captured["priced_count"], 15)
        priced_before = captured["priced_regular_season_moneyline"]["game_count"]
        self.assertEqual({name: (repo / name).read_bytes() for name in before}, before)
        day.finish()
        report = self.settle(repo, day)
        self.assertEqual(
            report["priced_regular_season_moneyline"]["game_count"], priced_before + 15)
        changed = {name for name in before if (repo / name).read_bytes() != before[name]}
        self.assertEqual(changed, {LEDGER, LEDGER.with_name("forward_prediction_summary.json")})
        self.assertTrue((repo / LEDGER).read_bytes().startswith(before[LEDGER]))

    def test_date_defaults_follow_taipei_and_reject_other_days(self) -> None:
        repo, day = self.new_repo(), Day()
        kwargs = {"repository_root": repo, "clock": day.clock, "transport": day.transport}
        self.assertEqual(capture_daily_slate(**kwargs)["target_date"], DAY)
        day.now = datetime(2099, 6, 15, 15, 59, tzinfo=UTC)
        self.assertEqual(settle_daily_slate(**kwargs)["target_date"], "2099-06-14")
        day.now = datetime(2099, 6, 15, 16, 1, tzinfo=UTC)  # just past midnight in Taipei
        self.assertEqual(settle_daily_slate(**kwargs)["target_date"], DAY)
        for wrong in ("2099-06-14", "2099-06-23"):
            with self.assertRaisesRegex(ValueError, "DAILY_TARGET_DATE_OUT_OF_RANGE"):
                capture_daily_slate(target_date=wrong, **kwargs)
        with self.assertRaisesRegex(ValueError, "MUST_BE_AWARE"):
            capture_daily_slate(repository_root=repo, clock=lambda: datetime(2099, 6, 15))


class DailySlateCliTests(SlateTestCase):
    def run_cli(self, module, function: str, day: Day, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        real = partial(getattr(module, function), clock=day.clock, transport=day.transport)
        with patch.object(module, function, real), redirect_stdout(out), redirect_stderr(err):
            code = module.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_two_commands_cover_the_day(self) -> None:
        repo, day = self.new_repo(), Day()
        _no_price(day)
        _starter_not_announced(day)
        root = ("--repository-root", str(repo))
        code, out, _ = self.run_cli(run_daily_moneyline_capture, "capture_daily_slate", day, *root)
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [
            "2099-06-15（MLB 官方日期）例行賽：15 場",
            "已凍結預測：14 場（這次新增 14）",
            "有合格賽前賠率：13 場",
            "沒有凍結：1 場（先發未公布 1）",
            "已凍結但沒有合格賠率：1 場（台彩沒有這場報價 1）",
            "目前進度（已結算且有賠率）：0/50",
        ])
        day.finish()
        code, out, _ = self.run_cli(run_daily_moneyline_settlement, "settle_daily_slate", day, *root)
        self.assertEqual(code, 0)
        self.assertIn("已結算：14 場（這次新增 14，其中有合格賠率 13）", out)
        self.assertTrue(out.rstrip().endswith("目前進度（已結算且有賠率）：13/50"), out)
        code, out, _ = self.run_cli(
            run_daily_moneyline_settlement, "settle_daily_slate", day, *root, "--date", DAY, "--json")
        self.assertEqual((code, json.loads(out)["settled_count"]), (0, 14))

    def test_failures_return_nonzero(self) -> None:
        repo, day = self.new_repo(), Day()
        root = ("--repository-root", str(repo))
        code, _, err = self.run_cli(
            run_daily_moneyline_capture, "capture_daily_slate", day, *root, "--date", "2020-01-01")
        self.assertEqual(code, 1)
        self.assertIn("DAILY_TARGET_DATE_OUT_OF_RANGE", err)
        day.transport = lambda request, timeout: b"not json"
        code, out, _ = self.run_cli(run_daily_moneyline_capture, "capture_daily_slate", day, *root)
        self.assertEqual(code, 1)
        self.assertIn("沒有完成", out)


if __name__ == "__main__":
    unittest.main()
