"""Historical validation of the closing-value calculation on the committed TSL archive.

The archive holds prices only. No frozen model prediction overlaps it with a
closing quote, so every game uses the HOME side as a fixed reference: the output
checks the pipeline and describes price movement, and says nothing about the model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping

from ...baseball.domain.canonical_utc import parse_canonical_utc
from ...infrastructure.sources.p39a_tsl_market_snapshot import _moneyline_prices
from ...infrastructure.sources.tsl_moneyline_history import (
    TSL_AUTHORITY_RAW_SHA256,
    TSL_MIGRATED_PATH,
)
from .audit_tsl_archive_eligibility import audit_tsl_archive_eligibility
from .moneyline_closing_value import (
    closing_time_error,
    closing_value,
    format_summary_lines,
    summarize_closing_values,
)

HISTORICAL_LABEL = "HISTORICAL_VALIDATION_NOT_FORWARD_RESULT"
REFERENCE_SELECTION = "HOME"
SCHEDULE_PATH = Path(
    "data/fixtures/p23f2_official_2026_history/raw/schedule_2026-03-25_2026-06-30.json"
)
SCHEDULE_SHA256 = "6950ed55ff1ddeb9b90f90138847ed7ebe79ce39d37614268d344af96eb65e55"
_ADMISSIBLE = ("SELECTED_LATEST_VALID_OBSERVATION", "VALID_NONSELECTED_OBSERVATION")


def replay_archive_closing_value(repository_root: str | Path) -> dict[str, Any]:
    """Use each game's earliest archived quote as the decision and its last as the close."""
    root = Path(repository_root)
    archive = root / TSL_MIGRATED_PATH
    audit = audit_tsl_archive_eligibility(
        archive,
        expected_source_sha256=TSL_AUTHORITY_RAW_SHA256,
        schedule_raw=(root / SCHEDULE_PATH).read_bytes(),
        expected_schedule_sha256=SCHEDULE_SHA256,
    )
    rows_by_game: dict[str, list[int]] = defaultdict(list)
    for decision in audit["row_decisions"]:
        if decision["reason"] in _ADMISSIBLE:
            rows_by_game[decision["provider_game_id"]].append(decision["source_row_index"])
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != TSL_AUTHORITY_RAW_SHA256:
        raise ValueError("TSL source changed during replay")
    lines = raw.splitlines()

    games, reasons = [], Counter()
    for game in audit["games"]:
        quotes = []
        for index in rows_by_game[game["provider_game_id"]]:
            row = json.loads(lines[index - 1])
            _, home, away, _ = _moneyline_prices(row)
            quotes.append((parse_canonical_utc(row["fetched_at"]), (home, away)))
        quotes.sort()
        (decided, decision_price), (closed, closing_price) = quotes[0], quotes[-1]
        if decided == closed:
            reasons["ONLY_ONE_QUOTE_TIME"] += 1
            continue
        start = min(parse_canonical_utc(game["scheduled_start_utc"]),
                    parse_canonical_utc(game["source_game_time_utc"]))
        error = closing_time_error(closed, start=start, decision_observed=decided)
        if error is not None:
            reasons[error] += 1
            continue
        games.append({
            "official_date": game["official_date"],
            "game_pk": game["game_pk"],
            "closing_value": closing_value(REFERENCE_SELECTION, decision_price, closing_price),
        })
    return {
        "schema_version": "moneyline_closing_value_replay.v1",
        "label": HISTORICAL_LABEL,
        "reference_selection": REFERENCE_SELECTION,
        "model_used": False,
        "archive_sha256": TSL_AUTHORITY_RAW_SHA256,
        "archived_game_count": len(audit["games"]),
        "missing_reasons": dict(sorted(reasons.items())),
        "summary": {**summarize_closing_values(games), "status": HISTORICAL_LABEL},
        "games": [{**game, "closing_value": str(game["closing_value"])} for game in games],
    }


def format_replay_lines(report: Mapping[str, Any]) -> list[str]:
    missing = report["missing_reasons"]
    return [
        "歷史驗證（不是前瞻成績，也沒有用到模型：每場固定看主隊那一邊）",
        f"存檔裡可用的比賽：{report['archived_game_count']} 場；"
        f"只有一個時間點 {missing.get('ONLY_ONE_QUOTE_TIME', 0)} 場、"
        f"最後一筆離開賽太久 {missing.get('CLOSING_QUOTE_TOO_EARLY', 0)} 場",
        *format_summary_lines(report["summary"]),
        "收盤價值不等於獲利。",
    ]


__all__ = ("format_replay_lines", "replay_archive_closing_value")
