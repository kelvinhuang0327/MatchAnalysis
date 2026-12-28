"""Settle every frozen regular-season Moneyline game of one official date.

P53A stays the settlement authority. This module fetches the official results
once, hands P53A only confirmed finals run by run, and reports the slate next to
the x/50 progress. A postponed, unfinished or malformed game stays pending and
never stops the others.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path
from typing import Any, Mapping
from urllib.request import Request

from ...infrastructure.providers.mlb_official_historical_source import (
    MLB_STATS_API_BASE,
    fetch_json_bytes,
    format_utc,
    normalize_schedule_payload,
)
from .daily_moneyline_capture import (
    STATUS_BLOCKED,
    STATUS_COMPLETED,
    FrozenGame,
    batch_stamp,
    captured_quotes,
    day_directory,
    format_daily_lines,
    format_reasons,
    frozen_games_for_date,
    is_not_played,
    is_priced,
    latest_capture_report,
    load_policy,
    new_game_row,
    priced_progress,
    summarize_rows,
    taipei_date,
)
from .p50c_prediction_run_ledger import (
    CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION,
    MONEYLINE_MARKET_ID,
    P50C_REPORT_RELATIVE_PATH,
    REGULAR_SEASON_GAME_TYPE,
    effective_game_type,
    effective_market_id,
    load_effective_forward_records,
)
from .p53a_daily_final_settlement import execute_daily_moneyline_final_settlement
from .prospective_pairing_capture import Clock, SourceCaptures, _json, bounded_public_get

DAILY_SETTLEMENT_SCHEMA = "daily_moneyline_settlement.v1"
RESULT_REQUESTS_PER_SLATE = 1

STATUS_NOTHING_FROZEN = "NO_FROZEN_PREDICTIONS"

PENDING_NOT_LISTED = "NOT_IN_OFFICIAL_RESULTS"
PENDING_NOT_FINAL = "NOT_FINAL"
PENDING_POSTPONED = "GAME_POSTPONED_OR_CANCELLED"
PENDING_RESULT_INVALID = "FINAL_RESULT_INVALID"
PENDING_SOURCE_FAILED = "RESULT_SOURCE_FAILED"
PENDING_SETTLEMENT_FAILED = "SETTLEMENT_FAILED"
PENDING_OTHER_RUN = "ALREADY_COUNTED_IN_ANOTHER_RUN"

PENDING_LABELS = {
    PENDING_NOT_LISTED: "官方當天賽果沒有這場",
    PENDING_NOT_FINAL: "還沒打完",
    PENDING_RESULT_INVALID: "官方賽果資料壞掉",
    PENDING_SOURCE_FAILED: "賽果來源失敗",
    PENDING_SETTLEMENT_FAILED: "結算失敗",
    PENDING_OTHER_RUN: "已算在另一筆凍結紀錄",
}


def _read_results(payload: Mapping[str, Any], target_date: str) -> tuple[dict[int, dict], dict[int, str]]:
    """Return confirmed finals by gamePk, and why every other listed game is pending."""
    finals: dict[int, dict] = {}
    pending: dict[int, str] = {}
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            game_pk = game.get("gamePk") if isinstance(game, Mapping) else None
            try:
                row = normalize_schedule_payload({"dates": [{"games": [game]}]})[0]
            except (AttributeError, KeyError, TypeError, ValueError):
                if isinstance(game_pk, int):
                    pending[game_pk] = PENDING_RESULT_INVALID
                continue
            if is_not_played(row["status"]) or row["official_date"] != target_date:
                pending[game_pk] = PENDING_POSTPONED
            elif not row["final"]:
                pending[game_pk] = PENDING_NOT_FINAL
            elif row["home_score"] is None or row["home_score"] == row["away_score"] or row["away_score"] is None:
                pending[game_pk] = PENDING_RESULT_INVALID
            else:
                finals[game_pk] = game
    return finals, {pk: reason for pk, reason in pending.items() if pk not in finals}


def _settled_run_by_game(repository_root: Path) -> dict[int, str]:
    """Map each already settled regular-season Moneyline game to the run that owns it."""
    owners: dict[int, str] = {}
    for row in load_effective_forward_records(repository_root / P50C_REPORT_RELATIVE_PATH / "ledger"):
        if (
            row.get("run_classification") == CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION
            and effective_market_id(row) == MONEYLINE_MARKET_ID
            and effective_game_type(row) == REGULAR_SEASON_GAME_TYPE
        ):
            owners.setdefault(row["game_identity"]["game_pk"], row["run_id"])
    return owners


def settle_daily_slate(
    *,
    repository_root: str | Path,
    target_date: str | None = None,
    clock: Clock = lambda: datetime.now(UTC),
    transport=bounded_public_get,
) -> dict[str, Any]:
    """Settle one official date and report its games, prices, reasons and x/50."""
    repo = Path(repository_root).resolve()
    now = clock()
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("CAPTURE_CLOCK_MUST_BE_AWARE")
    target = (
        taipei_date(now) - timedelta(days=1)
        if target_date is None
        else date.fromisoformat(target_date)
    ).isoformat()

    frozen, unreadable = frozen_games_for_date(repo, target)
    capture = latest_capture_report(repo, target) or {}
    rows: dict[Any, dict[str, Any]] = {}
    for index, saved in enumerate(capture.get("games", [])):
        key = saved["game_pk"] if isinstance(saved["game_pk"], int) else f"invalid-{index}"
        rows[key] = {**saved, "frozen_by_this_command": False}
    quotes, policy = captured_quotes(repo, target), load_policy(repo)
    by_run: dict[str, list[FrozenGame]] = defaultdict(list)
    for item in frozen:
        by_run[item.run.run_id].append(item)
        row = rows.setdefault(
            item.game_pk, new_game_row(item.game_pk, item.prediction["game_identity"])
        )
        if not row["frozen"]:
            row.update(frozen=True, run_id=item.run.run_id, excluded_reason=None,
                       quote_reason="CAPTURE_REPORT_MISSING")
        if not row["priced"] and is_priced(item.prediction, quotes, policy):
            row.update(priced=True, quote_reason=None)

    owners = _settled_run_by_game(repo)
    settled_before = {item.game_pk for item in frozen if item.game_pk in owners}
    pending: dict[int, str] = {}
    failures: dict[str, str] = {}
    report: dict[str, Any] = {
        "schema_version": DAILY_SETTLEMENT_SCHEMA,
        "target_date": target,
        "started_at_utc": format_utc(now),
        "status": STATUS_COMPLETED if frozen else STATUS_NOTHING_FROZEN,
        "error": None,
        "capture_report_found": bool(capture),
    }
    out = day_directory(repo, target) / f"settlement_{batch_stamp(now)}"
    captures = SourceCaptures(out, clock=clock, transport=transport,
                              request_limit=RESULT_REQUESTS_PER_SLATE)
    captures.purpose = "FINAL_RESULT"
    if frozen:
        out.mkdir(parents=True, exist_ok=False)
        try:
            raw, url = fetch_json_bytes(
                f"{MLB_STATS_API_BASE}/schedule",
                query={"sportId": "1", "startDate": target, "endDate": target,
                       "hydrate": "team", "gameType": REGULAR_SEASON_GAME_TYPE},
                opener=captures.fetch,
            )
            finals, pending = _read_results(json.loads(raw), target)
        except Exception as exc:  # nothing is settled without an official result
            report.update(status=STATUS_BLOCKED, error=f"{type(exc).__name__}: {exc}")
            finals, pending = {}, {item.game_pk: PENDING_SOURCE_FAILED for item in frozen}

        for run_id, items in by_run.items():
            # One game is one sample: only the run that owns it may settle it.
            owned = [i.game_pk for i in items if owners.setdefault(i.game_pk, run_id) == run_id]
            results = [finals[game_pk] for game_pk in owned if game_pk in finals]
            if not results:
                continue
            body = json.dumps({"dates": [{"date": target, "games": results}]}).encode("utf-8")

            def saved_results(request: Request, timeout: int, *, body: bytes = body) -> bytes:
                if request.full_url != url:
                    raise ValueError("SETTLEMENT_RESULT_URL_MISMATCH")
                return body

            try:
                execute_daily_moneyline_final_settlement(
                    run=items[0].run.run_dir,
                    repository_root=repo,
                    observed_at_utc=format_utc(captures.now()),
                    opener=saved_results,
                )
            except Exception as exc:  # one run must not stop the others
                failures[run_id] = f"{type(exc).__name__}: {exc}"

    settled = _settled_run_by_game(repo)
    for item in frozen:
        row = rows[item.game_pk]
        row["settled"] = item.game_pk in settled
        if row["settled"] and settled[item.game_pk] not in by_run:
            row.update(settled=False, pending_reason=PENDING_OTHER_RUN)
        elif row["settled"]:
            row["pending_reason"] = None
        elif item.run.run_id in failures:
            row.update(pending_reason=PENDING_SETTLEMENT_FAILED, detail=failures[item.run.run_id])
        else:
            row["pending_reason"] = pending.get(item.game_pk, PENDING_NOT_LISTED)
    games = list(rows.values())
    frozen_rows = [row for row in games if row["frozen"]]
    reasons: dict[str, int] = defaultdict(int)
    for row in frozen_rows:
        if row.get("pending_reason"):
            reasons[row["pending_reason"]] += 1
    report.update(
        summarize_rows(games),
        settled_count=sum(row.get("settled", False) for row in frozen_rows),
        newly_settled_count=sum(
            row.get("settled", False) and row["game_pk"] not in settled_before for row in frozen_rows
        ),
        settled_priced_count=sum(row.get("settled", False) and row["priced"] for row in frozen_rows),
        pending_reasons=dict(sorted(reasons.items())),
        settlement_failures=failures,
        unreadable_runs=unreadable,
        games=games,
        source_captures=captures.records,
        priced_regular_season_moneyline=priced_progress(repo),
    )
    if frozen:
        with (out / "settlement_report.json").open("xb") as handle:
            handle.write(_json(report))
    return report


def format_settlement_lines(report: Mapping[str, Any]) -> list[str]:
    lines = format_daily_lines({**report, "error": None})
    if not report["capture_report_found"]:
        lines.insert(0, "找不到這一天的賽前抓取報告，場數只算已凍結的場次")
    settled = (
        f"已結算：{report['settled_count']} 場（這次新增 {report['newly_settled_count']}，"
        f"其中有合格賠率 {report['settled_priced_count']}）"
    )
    extra = [settled]
    if report["pending_reasons"]:
        count = report["frozen_count"] - report["settled_count"]
        extra.append(
            f"已凍結但還沒結算：{count} 場（{format_reasons(report['pending_reasons'], PENDING_LABELS)}）"
        )
    extra.extend(f"結算出錯：{run_id}：{error}" for run_id, error in report["settlement_failures"].items())
    lines[-1:-1] = extra
    if report["error"]:
        lines.append(f"沒有完成：{report['error']}")
    return lines


__all__ = (
    "DAILY_SETTLEMENT_SCHEMA",
    "RESULT_REQUESTS_PER_SLATE",
    "format_settlement_lines",
    "settle_daily_slate",
)
