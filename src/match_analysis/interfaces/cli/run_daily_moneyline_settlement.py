"""Settle one day of frozen regular-season Moneyline games and print the x/50 progress."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ...application.use_cases.daily_moneyline_capture import STATUS_BLOCKED
from ...application.use_cases.daily_moneyline_settlement import (
    format_settlement_lines,
    settle_daily_slate,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        default=None,
        help="MLB official date in YYYY-MM-DD format. Defaults to yesterday in Taipei.",
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    args = parser.parse_args(argv)
    try:
        report = settle_daily_slate(repository_root=args.repository_root, target_date=args.date)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("\n".join(format_settlement_lines(report)))
    return 1 if report["status"] == STATUS_BLOCKED else 0


if __name__ == "__main__":
    raise SystemExit(main())
