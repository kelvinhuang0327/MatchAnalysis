"""Record closing quotes for frozen games that start soon and report closing value."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ...application.use_cases.daily_moneyline_capture import STATUS_BLOCKED
from ...application.use_cases.daily_moneyline_closing import (
    capture_closing_quotes,
    closing_value_report,
    format_closing_lines,
    format_closing_report_lines,
)
from ...application.use_cases.replay_moneyline_closing_value import (
    format_replay_lines,
    replay_archive_closing_value,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date",
        default=None,
        help="MLB official date in YYYY-MM-DD format. Defaults to the current US Eastern date.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true",
                      help="Print the running total without contacting any source.")
    mode.add_argument("--replay-history", action="store_true",
                      help="Validate the calculation on the archived TSL quotes; not a forward result.")
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    args = parser.parse_args(argv)
    try:
        if args.replay_history:
            report = replay_archive_closing_value(args.repository_root)
            lines = format_replay_lines(report)
        else:
            report, lines = {}, []
            if not args.report_only:
                captured = capture_closing_quotes(
                    repository_root=args.repository_root, target_date=args.date)
                report["capture"] = captured
                lines += [*format_closing_lines(captured), ""]
            total = report["total"] = closing_value_report(repository_root=args.repository_root)
            lines += format_closing_report_lines(total)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) if args.json else "\n".join(lines))
    return 1 if report.get("capture", {}).get("status") == STATUS_BLOCKED else 0


if __name__ == "__main__":
    raise SystemExit(main())
