"""Closing value of the side the model selected: arithmetic and statistics only.

Closing quote: the last qualified two-sided quote before the scheduled start,
observed at most ``CLOSING_WINDOW_SECONDS`` before it and after the decision quote.

Closing value: the selected side's no-vig probability at the close minus the same
probability at the decision. Vig is removed proportionally, each side's 1/odds
divided by the sum of both, as in P28AB's SIMPLE_TWO_WAY_NORMALIZATION. A positive
value says the price moved towards the model's side. It is not a profit.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from decimal import Decimal
import math
import random
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from .p50c_prediction_run_ledger import MINIMUM_CONCLUSIVE_GAME_COUNT

CLOSING_WINDOW_SECONDS = 30 * 60
VIG_REMOVAL_METHOD = "PROPORTIONAL_TWO_WAY_NORMALIZATION"

# Games of one date move together, so whole dates are resampled, not games.
BOOTSTRAP_SEED = 20261226
BOOTSTRAP_RESAMPLES = 2000
# With fewer dates a date-resampled 95% interval is clearly too narrow.
MINIMUM_CLOSING_DATE_COUNT = 10

REASON_AFTER_START = "CLOSING_QUOTE_NOT_BEFORE_START"
REASON_TOO_EARLY = "CLOSING_QUOTE_TOO_EARLY"
REASON_NOT_AFTER_DECISION = "CLOSING_QUOTE_NOT_AFTER_DECISION"

STATUS_INSUFFICIENT = "INSUFFICIENT_SAMPLE"
STATUS_POSITIVE = "INTERVAL_ABOVE_ZERO"
STATUS_NEGATIVE = "INTERVAL_BELOW_ZERO"
STATUS_NO_DIFFERENCE = "INTERVAL_INCLUDES_ZERO"


def closing_time_error(
    observed: datetime, *, start: datetime, decision_observed: datetime
) -> str | None:
    """Say why a quote observed at this time cannot be the closing quote."""
    if observed >= start:
        return REASON_AFTER_START
    if (start - observed).total_seconds() > CLOSING_WINDOW_SECONDS:
        return REASON_TOO_EARLY
    if observed <= decision_observed:
        return REASON_NOT_AFTER_DECISION
    return None


def no_vig_probability(selection: str, home_odds: Decimal, away_odds: Decimal) -> Decimal:
    """Selected side's probability; (1/home) / (1/home + 1/away) = away / (home + away)."""
    if selection not in ("HOME", "AWAY"):
        raise ValueError("SELECTION_MUST_BE_HOME_OR_AWAY")
    if home_odds <= 1 or away_odds <= 1:
        raise ValueError("DECIMAL_ODDS_MUST_EXCEED_ONE")
    other = away_odds if selection == "HOME" else home_odds
    return other / (home_odds + away_odds)


def closing_value(
    selection: str, decision: tuple[Decimal, Decimal], closing: tuple[Decimal, Decimal]
) -> Decimal:
    """Probability change of the selected side; each price is (home odds, away odds)."""
    return no_vig_probability(selection, *closing) - no_vig_probability(selection, *decision)


def grouped_mean_interval_95(
    groups: Iterable[Sequence[Decimal]], *, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float] | None:
    """Percentile interval of the mean after resampling whole groups with replacement."""
    totals = [(float(sum(group)), len(group)) for group in groups if group]
    if len(totals) < 2:
        return None  # one group resamples to itself; a zero-width interval would mislead
    generator = random.Random(seed)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        drawn = generator.choices(totals, k=len(totals))
        means.append(math.fsum(total for total, _ in drawn) / sum(count for _, count in drawn))
    means.sort()
    tail = round(BOOTSTRAP_RESAMPLES * 0.025)
    return means[tail], means[-tail - 1]


def _text(value: Decimal | float) -> str:
    return f"{value:.6f}"


def summarize_closing_values(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize rows carrying ``official_date``, ``game_pk`` and Decimal ``closing_value``."""
    ordered = sorted(rows, key=lambda row: (row["official_date"], row["game_pk"]))
    by_date: dict[str, list[Decimal]] = defaultdict(list)
    for row in ordered:
        by_date[row["official_date"]].append(row["closing_value"])
    values = [row["closing_value"] for row in ordered]
    count, dates = len(values), len(by_date)
    interval = grouped_mean_interval_95(by_date.values())
    positive = sum(value > 0 for value in values)
    if (count < MINIMUM_CONCLUSIVE_GAME_COUNT or dates < MINIMUM_CLOSING_DATE_COUNT
            or interval is None):
        status = STATUS_INSUFFICIENT
    elif interval[0] > 0:
        status = STATUS_POSITIVE
    elif interval[1] < 0:
        status = STATUS_NEGATIVE
    else:
        status = STATUS_NO_DIFFERENCE
    return {
        "metric": "SELECTED_SIDE_NO_VIG_PROBABILITY_AT_CLOSE_MINUS_AT_DECISION",
        "vig_removal": VIG_REMOVAL_METHOD,
        "closing_window_seconds": CLOSING_WINDOW_SECONDS,
        "game_count": count,
        "date_count": dates,
        "required_game_count": MINIMUM_CONCLUSIVE_GAME_COUNT,
        "required_date_count": MINIMUM_CLOSING_DATE_COUNT,
        "mean": _text(sum(values) / count) if count else None,
        "median": _text(median(values)) if count else None,
        "mean_interval_95": [_text(bound) for bound in interval] if interval else None,
        "interval_method": "PERCENTILE_BOOTSTRAP_OF_OFFICIAL_DATES",
        "interval_seed": BOOTSTRAP_SEED,
        "interval_resamples": BOOTSTRAP_RESAMPLES,
        "positive_count": positive,
        "unchanged_count": sum(value == 0 for value in values),
        "negative_count": sum(value < 0 for value in values),
        "positive_rate": _text(Decimal(positive) / count) if count else None,
        "status": status,
        "is_profit": False,
    }


def _points(value: str) -> str:
    return f"{Decimal(value) * 100:+.2f}"


def format_summary_lines(summary: Mapping[str, Any]) -> list[str]:
    """Render the numbers without a verdict; callers add the one that applies."""
    count = summary["game_count"]
    lines = [f"收盤價值：{count} 場、{summary['date_count']} 天"]
    if not count:
        return lines
    lines.append(
        f"平均 {_points(summary['mean'])}、中位數 {_points(summary['median'])} 個百分點"
        "（去水後機率，收盤減決策當下）"
    )
    interval = summary["mean_interval_95"]
    lines.append(
        "平均的 95% 區間："
        + (f"{_points(interval[0])} 到 {_points(interval[1])} 個百分點（按日期重抽樣）"
           if interval else "只有 1 天，算不出來")
    )
    lines.append(
        f"正值 {summary['positive_count']} 場（{Decimal(summary['positive_rate']) * 100:.1f}%）、"
        f"不變 {summary['unchanged_count']} 場、負值 {summary['negative_count']} 場"
    )
    return lines


__all__ = (
    "BOOTSTRAP_SEED",
    "CLOSING_WINDOW_SECONDS",
    "MINIMUM_CLOSING_DATE_COUNT",
    "closing_time_error",
    "closing_value",
    "format_summary_lines",
    "grouped_mean_interval_95",
    "no_vig_probability",
    "summarize_closing_values",
)
