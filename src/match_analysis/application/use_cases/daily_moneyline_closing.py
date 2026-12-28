"""Record one closing quote per frozen game and report the closing value.

Run it as often as you like shortly before games start. It reads the sources only
when a frozen, already priced game is inside the closing window and has no closing
quote yet. Each closing quote is a new write-once file under ``closing_value_v1``;
its name keeps it out of the x/50 quote loader, and no existing record is changed.
No scheduler, no orders, no model change.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...infrastructure.providers.mlb_official_historical_source import format_utc, parse_utc
from .daily_moneyline_capture import (
    DAILY_CAPTURE_RELATIVE_PATH,
    QUOTE_REQUESTS_PER_SLATE,
    REASON_ALREADY_FINAL,
    REASON_POSTPONED,
    REASON_QUOTE_MISSING,
    REASON_ROW_INVALID,
    SCHEDULE_REQUESTS_PER_SLATE,
    STATUS_BLOCKED,
    STATUS_COMPLETED,
    FrozenGame,
    Slate,
    SlateQuotes,
    batch_stamp,
    captured_quotes,
    fetch_slate_quotes,
    first_by_game_pk,
    format_reasons,
    frozen_games_for_date,
    is_not_played,
    load_policy,
    read_slate,
)
from .moneyline_closing_value import (
    CLOSING_WINDOW_SECONDS,
    REASON_AFTER_START,
    REASON_NOT_AFTER_DECISION,
    REASON_TOO_EARLY,
    STATUS_INSUFFICIENT,
    STATUS_NEGATIVE,
    STATUS_NO_DIFFERENCE,
    STATUS_POSITIVE,
    closing_time_error,
    closing_value,
    format_summary_lines,
    summarize_closing_values,
)
from .p50c_market_comparison import (
    MarketComparisonPolicy,
    _identity_matches,
    _quote_error,
    _select_quote,
)
from .p50c_prediction_run_ledger import PAPER_DECISION_REPORT_RELATIVE_PATH, read_json_object
from .p52a_daily_prediction_freeze import _p52a_game_identity, fetch_mlb_schedule_data
from .prospective_pairing_capture import (
    SCHEDULE_FIELDS,
    Clock,
    SourceCaptures,
    _json,
    bounded_public_get,
)

CLOSING_REPORT_SCHEMA = "daily_moneyline_closing.v1"
CLOSING_QUOTE_SCHEMA = "moneyline_closing_quote.v1"
CLOSING_RELATIVE_PATH = PAPER_DECISION_REPORT_RELATIVE_PATH / "closing_value_v1"
CLOSING_REPORT_NAME = "closing_report.json"
REQUEST_LIMIT = SCHEDULE_REQUESTS_PER_SLATE + QUOTE_REQUESTS_PER_SLATE

# MLB's official date is the US Eastern date; it changes at noon in Taipei.
OFFICIAL_DATE_TIMEZONE = timezone(timedelta(hours=-4))
# Warmup is abstract state "Live" at MLB, so only the detailed state says "not started".
_PREGAME_STATUS_PREFIXES = ("Scheduled", "Pre-Game", "Warmup", "Delayed Start")

REASON_NO_DECISION_QUOTE = "DECISION_QUOTE_MISSING"
REASON_NOT_DUE = "CLOSING_NOT_DUE_YET"
REASON_DUE = "CLOSING_DUE_NOW"
REASON_MISSED = "CLOSING_NEVER_CAPTURED"
REASON_RECORD_INVALID = "CLOSING_RECORD_INVALID"
REASON_NOT_LISTED = "GAME_NOT_IN_OFFICIAL_SCHEDULE"
REASON_IDENTITY_CHANGED = "OFFICIAL_IDENTITY_CHANGED"
REASON_NOT_PREGAME_STATUS = "OFFICIAL_STATUS_NOT_PREGAME"
REASON_SCHEDULE_FAILED = "SCHEDULE_SOURCE_FAILED"
REASON_CLOSING_FAILED = "CLOSING_CAPTURE_FAILED"

_WINDOW_MINUTES = CLOSING_WINDOW_SECONDS // 60
CLOSING_LABELS = {
    REASON_NO_DECISION_QUOTE: "決策當下就沒有合格賠率",
    REASON_NOT_DUE: f"還沒到開賽前 {_WINDOW_MINUTES} 分鐘",
    REASON_DUE: "可以抓了，還沒抓",
    REASON_MISSED: "已開賽，沒在時間內抓",
    REASON_RECORD_INVALID: "收盤紀錄檔壞掉或不符",
    REASON_NOT_LISTED: "官方當天賽程沒有這場",
    REASON_IDENTITY_CHANGED: "官方開賽時間或隊伍和凍結時不同",
    REASON_NOT_PREGAME_STATUS: "官方狀態已不是賽前",
    REASON_SCHEDULE_FAILED: "官方賽程抓取失敗",
    REASON_CLOSING_FAILED: "收盤處理失敗",
    REASON_AFTER_START: "抓到時已開賽",
    REASON_TOO_EARLY: "報價離開賽太久",
    REASON_NOT_AFTER_DECISION: "報價沒有比決策當下更新",
}
CONCLUSIONS = {
    STATUS_POSITIVE: "95% 區間都在 0 以上：模型選的那邊，收盤時機率平均往上走。",
    STATUS_NEGATIVE: "95% 區間都在 0 以下：模型選的那邊，收盤時機率平均往下走。",
    STATUS_NO_DIFFERENCE: "95% 區間包含 0：看不出模型比市場早一步。",
}


def official_date(moment: datetime) -> date:
    return moment.astimezone(OFFICIAL_DATE_TIMEZONE).date()


def closing_directory(repository_root: Path, target_date: str) -> Path:
    return repository_root / CLOSING_RELATIVE_PATH / target_date


def _closing_path(repository_root: Path, item: FrozenGame) -> Path:
    identity = item.prediction["game_identity"]
    return closing_directory(repository_root, identity["official_date"]) / f"{item.game_pk}.json"


def _start(item: FrozenGame) -> datetime:
    return parse_utc(item.prediction["game_identity"]["scheduled_start_utc"])


def _odds(quote: Mapping[str, Any]) -> tuple[Decimal, Decimal]:
    return Decimal(quote["home_decimal_odds"]), Decimal(quote["away_decimal_odds"])


def _closing_quote_error(item: FrozenGame, decision: Mapping[str, Any], quote: Mapping[str, Any],
                         policy: MarketComparisonPolicy) -> str | None:
    """Apply the x/50 identity, source and price checks, then the closing time rule."""
    if not _identity_matches(item.prediction, quote):
        return "QUOTE_IDENTITY_MISMATCH"
    error = closing_time_error(
        parse_utc(quote["observed_at_utc"]),
        start=_start(item),
        decision_observed=parse_utc(decision["observed_at_utc"]),
    )
    return error or _quote_error(quote, prediction=item.prediction, policy=policy)[0]


def _read_closing(repository_root: Path, item: FrozenGame, decision: Mapping[str, Any],
                  policy: MarketComparisonPolicy) -> tuple[Mapping[str, Any] | None, str | None]:
    """Return (closing quote, problem); both are None when nothing was recorded."""
    path = _closing_path(repository_root, item)
    if not path.exists():
        return None, None
    try:
        record = read_json_object(path)
        expected = {
            "schema_version": CLOSING_QUOTE_SCHEMA,
            "run_id": item.run.run_id,
            "prediction_fingerprint": item.prediction["prediction_fingerprint"],
            "decision_snapshot_identity": decision["snapshot_identity"],
        }
        if any(record.get(key) != value for key, value in expected.items()):
            return None, "RECORD_BELONGS_TO_ANOTHER_DECISION"
        problem = _closing_quote_error(item, decision, record["quote"], policy)
        return (None, problem) if problem else (record["quote"], None)
    except (ArithmeticError, AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _write_closing(repository_root: Path, out: Path, item: FrozenGame,
                   decision: Mapping[str, Any], quote: Mapping[str, Any]) -> bool:
    """Publish the first closing quote atomically; an existing one always wins."""
    record = {
        "schema_version": CLOSING_QUOTE_SCHEMA,
        "game_pk": item.game_pk,
        "official_date": item.prediction["game_identity"]["official_date"],
        "run_id": item.run.run_id,
        "prediction_fingerprint": item.prediction["prediction_fingerprint"],
        "decision_snapshot_identity": decision["snapshot_identity"],
        "seconds_before_start": (_start(item) - parse_utc(quote["observed_at_utc"])).total_seconds(),
        "source_capture_root": out.relative_to(repository_root).as_posix(),
        "quote": quote,
    }
    draft = out / f"{item.game_pk}.json.tmp"
    draft.write_bytes(_json(record))
    try:
        os.link(draft, _closing_path(repository_root, item))
    except FileExistsError:
        return False
    finally:
        draft.unlink()
    return True


def _last_attempts(repository_root: Path, target_date: str) -> dict[int, tuple[str, str | None]]:
    """Latest failed attempt per game; a report that cannot be read explains nothing."""
    attempts: dict[int, tuple[str, str | None]] = {}
    for path in sorted(closing_directory(repository_root, target_date).glob(f"*/{CLOSING_REPORT_NAME}")):
        try:
            games = read_json_object(path)["games"]
        except (KeyError, OSError, ValueError):
            continue
        attempts.update(
            {row["game_pk"]: (row["closing_reason"], row["detail"])
             for row in games if row["attempted"] and row["closing_reason"]}
        )
    return attempts


def _game_row(repository_root: Path, item: FrozenGame, quotes: Sequence[Mapping[str, Any]],
              attempts: Mapping[int, tuple[str, str | None]], policy: MarketComparisonPolicy,
              now: datetime) -> dict[str, Any]:
    """Describe one frozen game from the files on disk alone."""
    identity, selection = item.prediction["game_identity"], item.prediction["model_identity"]["selection"]
    decision, _ = _select_quote(item.prediction, quotes, policy=policy)
    row: dict[str, Any] = {
        "official_date": identity["official_date"],
        "game_pk": item.game_pk,
        "game_number": identity["game_number"],
        "matchup": f"{identity['away_team_code']} @ {identity['home_team_code']}",
        "scheduled_start_utc": identity["scheduled_start_utc"],
        "run_id": item.run.run_id,
        "selection": selection,
        "decision_quote": decision,
        "closing_quote": None,
        "closing_value": None,
        "closing_reason": None,
        "detail": None,
        "attempted": False,
    }
    if decision is None:
        row["closing_reason"] = REASON_NO_DECISION_QUOTE
        return row
    closing, problem = _read_closing(repository_root, item, decision, policy)
    remaining = (_start(item) - now).total_seconds()
    if closing is not None:
        row.update(closing_quote=closing,
                   closing_value=closing_value(selection, _odds(decision), _odds(closing)))
    elif problem is not None:
        row.update(closing_reason=REASON_RECORD_INVALID, detail=problem)
    elif remaining > CLOSING_WINDOW_SECONDS:
        row["closing_reason"] = REASON_NOT_DUE
    else:
        default = (REASON_DUE if remaining > 0 else REASON_MISSED, None)
        row["closing_reason"], row["detail"] = attempts.get(item.game_pk, default)
    return row


def _date_rows(repository_root: Path, target_date: str, frozen: Sequence[FrozenGame],
               policy: MarketComparisonPolicy, now: datetime) -> list[dict[str, Any]]:
    quotes = captured_quotes(repository_root, target_date)
    attempts = _last_attempts(repository_root, target_date)
    rows = [_game_row(repository_root, item, quotes, attempts, policy, now)
            for item in first_by_game_pk(frozen).values()]
    return sorted(rows, key=lambda row: (row["scheduled_start_utc"], row["game_pk"]))


def _missing_reasons(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(r["closing_reason"] for r in rows if r["closing_reason"]).items()))


def _public_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, "closing_value": None if row["closing_value"] is None else str(row["closing_value"])}
            for row in rows]


def closing_value_report(*, repository_root: str | Path,
                         clock: Clock = lambda: datetime.now(UTC)) -> dict[str, Any]:
    """Summarize every date the daily capture command has run on; writes nothing."""
    repo, now, policy = Path(repository_root).resolve(), clock(), load_policy(Path(repository_root))
    frozen, unreadable = frozen_games_for_date(repo, None)
    by_date: dict[str, list[FrozenGame]] = {}
    for item in frozen:
        by_date.setdefault(item.prediction["game_identity"]["official_date"], []).append(item)
    rows = [
        row
        for target, items in sorted(by_date.items())
        if (repo / DAILY_CAPTURE_RELATIVE_PATH / target).is_dir()
        for row in _date_rows(repo, target, items, policy, now)
    ]
    return {
        "frozen_count": len(rows),
        "missing_reasons": _missing_reasons(rows),
        "summary": summarize_closing_values(r for r in rows if r["closing_value"] is not None),
        "unreadable_runs": unreadable,
        "games": _public_rows(rows),
    }


def _official_error(item: FrozenGame, slate: Slate) -> str | None:
    """Reject a game the official schedule no longer shows as the same unstarted game."""
    game = next((g for g in slate.games if g["game_pk"] == item.game_pk), None)
    if game is None:
        broken = any(row["game_pk"] == item.game_pk for row in slate.invalid_rows)
        return REASON_ROW_INVALID if broken else REASON_NOT_LISTED
    if is_not_played(game["status_detail"]):
        return REASON_POSTPONED
    if game["final"]:
        return REASON_ALREADY_FINAL
    if not game["status_detail"].startswith(_PREGAME_STATUS_PREFIXES):
        return REASON_NOT_PREGAME_STATUS
    if not _identity_matches(item.prediction, {"game_identity": _p52a_game_identity(game)}):
        return REASON_IDENTITY_CHANGED
    return None


def _find_closing(item: FrozenGame, decision: Mapping[str, Any], prices: SlateQuotes,
                  policy: MarketComparisonPolicy
                  ) -> tuple[Mapping[str, Any] | None, str | None, str | None]:
    """Return (closing quote, reason, detail) for one game of the slate just read."""
    if prices.observed >= _start(item):
        return None, REASON_AFTER_START, None
    quotes, issue, failure, missing_detail = prices.match(item)
    if failure is not None:
        return None, *failure
    matched = [quote for quote in quotes if _identity_matches(item.prediction, quote)]
    if issue or len(matched) > 1:
        return None, issue or "QUOTE_AMBIGUOUS", None
    if not matched:
        rejection = prices.rejection(item, decision["source_identity"]["source_match_id"])
        return None, REASON_QUOTE_MISSING, rejection or missing_detail
    error = _closing_quote_error(item, decision, matched[0], policy)
    return (None, error, None) if error else (matched[0], None, None)


def _capture_due(repo: Path, target: str, out: Path, captures: SourceCaptures,
                 due: Mapping[int, FrozenGame], rows: Mapping[int, dict[str, Any]],
                 policy: MarketComparisonPolicy) -> tuple[int, str | None]:
    """Try every due game once; return (new closings, error that stopped the slate)."""
    try:
        payload, _, _ = fetch_mlb_schedule_data(
            target, target, fields=SCHEDULE_FIELDS, opener=captures.fetch)
        slate = read_slate(payload, target)
    except Exception as exc:  # without the official schedule no game can be identified
        error = f"{type(exc).__name__}: {exc}"
        for game_pk in due:
            rows[game_pk].update(closing_reason=REASON_SCHEDULE_FAILED, detail=error)
        return 0, error
    waiting = []
    for game_pk, item in due.items():
        reason = _official_error(item, slate)
        if reason is None:
            waiting.append(item)
        else:
            rows[game_pk].update(closing_reason=reason, detail=None)
    if not waiting:
        return 0, None
    schedule = json.dumps(slate.shared_payload, ensure_ascii=False).encode("utf-8")
    prices = fetch_slate_quotes(repo, captures, schedule, waiting)
    recorded = 0
    for item in waiting:
        row = rows[item.game_pk]
        decision = row["decision_quote"]
        try:
            quote, reason, detail = _find_closing(item, decision, prices, policy)
            if quote is not None:
                recorded += _write_closing(repo, out, item, decision, quote)
        except Exception as exc:  # one malformed game must not stop the others
            reason, detail = REASON_CLOSING_FAILED, f"{type(exc).__name__}: {exc}"
        row.update(closing_reason=reason, detail=detail)
    return recorded, None


def capture_closing_quotes(
    *,
    repository_root: str | Path,
    target_date: str | None = None,
    clock: Clock = lambda: datetime.now(UTC),
    transport=bounded_public_get,
) -> dict[str, Any]:
    """Record closing quotes for the frozen games of one official date that start soon."""
    repo = Path(repository_root).resolve()
    now = clock()
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("CAPTURE_CLOCK_MUST_BE_AWARE")
    target = (official_date(now) if target_date is None else date.fromisoformat(target_date)).isoformat()
    policy = load_policy(repo)
    frozen, _ = frozen_games_for_date(repo, target)
    rows = _date_rows(repo, target, frozen, policy, now)
    # An earlier failed attempt keeps its reason but is retried until the start.
    due_rows = {
        row["game_pk"]: row for row in rows
        if row["decision_quote"] is not None and row["closing_quote"] is None
        and row["closing_reason"] not in (REASON_RECORD_INVALID, REASON_NOT_DUE)
        and parse_utc(row["scheduled_start_utc"]) > now
    }
    report: dict[str, Any] = {
        "schema_version": CLOSING_REPORT_SCHEMA,
        "target_date": target,
        "started_at_utc": format_utc(now),
        "status": STATUS_COMPLETED,
        "error": None,
        "closing_window_seconds": CLOSING_WINDOW_SECONDS,
        "newly_recorded_count": 0,
        "source_captures": [],
        "request_limit": REQUEST_LIMIT,
    }
    out = closing_directory(repo, target) / batch_stamp(now)
    if due_rows:
        out.mkdir(parents=True, exist_ok=False)
        captures = SourceCaptures(out, clock=clock, transport=transport, request_limit=REQUEST_LIMIT)
        due = {pk: item for pk, item in first_by_game_pk(frozen).items() if pk in due_rows}
        recorded, error = _capture_due(repo, target, out, captures, due, due_rows, policy)
        # Disk is the authority: read back what was recorded, keep why the rest was not.
        reread = {row["game_pk"]: row for row in _date_rows(repo, target, frozen, policy, now)}
        for game_pk, attempt in due_rows.items():
            row = reread[game_pk]
            row["attempted"] = True
            if row["closing_quote"] is None:
                row.update(closing_reason=attempt["closing_reason"] or row["closing_reason"],
                           detail=attempt["detail"] or row["detail"])
        rows = list(reread.values())
        report.update(newly_recorded_count=recorded, source_captures=captures.records)
        if error is not None:
            report.update(status=STATUS_BLOCKED, error=error)
    report.update(
        frozen_count=len(rows),
        closing_count=sum(row["closing_quote"] is not None for row in rows),
        missing_reasons=_missing_reasons(rows),
        games=_public_rows(rows),
    )
    if due_rows:
        with (out / CLOSING_REPORT_NAME).open("xb") as handle:
            handle.write(_json(report))
    return report


def format_closing_lines(report: Mapping[str, Any]) -> list[str]:
    """Render one date's closing quotes and why the others are missing."""
    if not report["frozen_count"]:
        return [f"{report['target_date']}（MLB 官方日期）沒有已凍結的例行賽獨贏預測"]
    lines = [
        f"{report['target_date']}（MLB 官方日期）已凍結：{report['frozen_count']} 場",
        f"有收盤賠率：{report['closing_count']} 場（這次新增 {report['newly_recorded_count']}）",
    ]
    lines.extend(_missing_lines(report))
    if report["error"]:
        lines.append(f"沒有完成：{report['error']}")
    return lines


def _missing_lines(report: Mapping[str, Any]) -> list[str]:
    missing = sum(report["missing_reasons"].values())
    reasons = format_reasons(report["missing_reasons"], CLOSING_LABELS)
    return [f"沒有收盤賠率：{missing} 場（{reasons}）"] if missing else []


def format_closing_report_lines(report: Mapping[str, Any]) -> list[str]:
    """Render the running total, its interval and a verdict that is never about profit."""
    summary = report["summary"]
    lines = [f"累計已凍結：{report['frozen_count']} 場", *_missing_lines(report),
             *format_summary_lines(summary)]
    lines.append(
        f"還不能下結論（至少要 {summary['required_game_count']} 場、{summary['required_date_count']} 天）"
        if summary["status"] == STATUS_INSUFFICIENT
        else CONCLUSIONS[summary["status"]]
    )
    lines.append("收盤價值不等於獲利，也不計入 x/50。")
    lines.extend(f"讀不到的凍結紀錄：{issue}" for issue in report["unreadable_runs"])
    return lines


__all__ = (
    "CLOSING_RELATIVE_PATH",
    "REQUEST_LIMIT",
    "capture_closing_quotes",
    "closing_value_report",
    "format_closing_lines",
    "format_closing_report_lines",
    "official_date",
)
