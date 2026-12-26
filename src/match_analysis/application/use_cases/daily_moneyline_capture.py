"""Freeze and price one regular-season Moneyline slate with a single command.

This module only orchestrates existing authorities, once per game:
P52A/P50C freeze the prediction, P32A/P28AB identify the TSL quote and
``assess_pair`` decides whether the pair is usable. Schedule, starter logs and
TSL payloads are fetched once and shared by the whole slate. Usable quotes are
written to new files under ``report/moneyline_paper_decision_v1`` where the P50C
forward summary counts them. No scheduler, no orders, no model change.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path
import ssl
import subprocess
import tempfile
from typing import Any, Mapping, Sequence
from urllib.request import Request

from ...infrastructure.providers.mlb_official_historical_source import (
    format_utc,
    normalize_schedule_payload,
    parse_utc,
)
from ...infrastructure.sources.tsl_moneyline_acquisition import TslBlob3rdClient
from ...infrastructure.sources.tsl_moneyline_history import TSL_LOCAL_TIMEZONE
from .acquire_tsl_moneyline_snapshot import (
    P32A_MAX_TARGET_DATE_OFFSET_DAYS,
    STOP_P32A_NO_QUALIFIED_OBSERVATIONS,
    STOP_P32A_NO_TARGET_SLATE,
    STOP_P32A_TARGET_COVERAGE,
    acquire_tsl_moneyline_snapshot,
)
from .moneyline_paper_decision import (
    DATA_MODE_PROSPECTIVE,
    FrozenPredictionRun,
    load_frozen_prediction_run,
)
from .p32a_frozen_moneyline_quotes import quotes_from_acquisition
from .p50c_market_comparison import MarketComparisonPolicy, _select_quote
from .p50c_prediction_run_ledger import (
    CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION,
    MINIMUM_CONCLUSIVE_GAME_COUNT,
    P50C_REPORT_RELATIVE_PATH,
    P50C_TASK_ID,
    PAPER_DECISION_REPORT_RELATIVE_PATH,
    REGULAR_SEASON_GAME_TYPE,
    get_p50c_forward_summary,
    read_json_object,
    read_jsonl_objects,
)
from .p52a_daily_prediction_freeze import (
    EXCLUSION_NOT_FUTURE_GAME,
    _p52a_game_identity,
    execute_daily_moneyline_prediction_freeze,
    fetch_mlb_schedule_data,
    fetch_pitcher_game_logs,
    parse_schedule_rows,
)
from .prospective_pairing_capture import (
    SCHEDULE_FIELDS,
    Clock,
    SourceCaptures,
    _json,
    assess_matched_quote,
    bounded_public_get,
    pair_policy_from_state,
)

DAILY_CAPTURE_SCHEMA = "daily_moneyline_capture.v1"
DAILY_CAPTURE_RELATIVE_PATH = PAPER_DECISION_REPORT_RELATIVE_PATH / "daily_capture_v1"
CAPTURE_REPORT_NAME = "capture_report.json"
QUOTE_FILE_NAME = "quote_snapshots.jsonl"

HISTORY_DAYS = 45
SCHEDULE_REQUESTS_PER_SLATE = 1
STARTER_REQUESTS_PER_GAME = 2
# TSL publishes live games, the sport list, and the zh (then en) pregame list.
QUOTE_REQUESTS_PER_SLATE = 4

STATUS_COMPLETED = "COMPLETED"
STATUS_BLOCKED = "BLOCKED"

REASON_POSTPONED = "GAME_POSTPONED_OR_CANCELLED"
REASON_ALREADY_FINAL = "GAME_ALREADY_FINAL"
REASON_ROW_INVALID = "SCHEDULE_ROW_INVALID"
REASON_TEAM_HISTORY_INVALID = "TEAM_SCHEDULE_ROW_INVALID"
REASON_STARTER_SOURCE_FAILED = "STARTER_SOURCE_FAILED"
REASON_FREEZE_FAILED = "FREEZE_FAILED"
REASON_PAIRING_FAILED = "PAIRING_FAILED"
REASON_QUOTE_MISSING = "QUOTE_MISSING"
REASON_NOT_PREGAME = "FREEZE_OR_DECISION_NOT_PREGAME"
REASON_QUOTE_SOURCE_FAILED = "QUOTE_SOURCE_FAILED"
REASON_QUOTE_CERTIFICATE_FAILED = "QUOTE_SOURCE_CERTIFICATE_FAILED"

# curl exit codes for a peer certificate or CA bundle that cannot be verified.
_CURL_CERTIFICATE_EXIT_CODES = frozenset({51, 60, 77})
_NOT_PLAYED_PREFIXES = ("Postponed", "Cancelled", "Canceled", "Suspended")
# The TSL payload was readable but simply had no price for these games.
_NO_PRICE_STOPS = (
    STOP_P32A_NO_QUALIFIED_OBSERVATIONS,
    STOP_P32A_NO_TARGET_SLATE,
    STOP_P32A_TARGET_COVERAGE,
)


def daily_request_limit(game_count: int) -> int:
    """Upper bound on source requests for one slate of ``game_count`` games."""
    return (
        SCHEDULE_REQUESTS_PER_SLATE
        + STARTER_REQUESTS_PER_GAME * game_count
        + QUOTE_REQUESTS_PER_SLATE
    )


def is_not_played(status_detail: str) -> bool:
    """MLB reports postponed and cancelled games with abstract state ``Final``."""
    return status_detail.startswith(_NOT_PLAYED_PREFIXES)


def taipei_date(moment: datetime) -> date:
    return moment.astimezone(TSL_LOCAL_TIMEZONE).date()


def day_directory(repository_root: Path, target_date: str) -> Path:
    return repository_root / DAILY_CAPTURE_RELATIVE_PATH / target_date


def batch_stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")


@dataclass(slots=True)
class Slate:
    """One official date: valid games, broken rows and the shared model schedule."""

    games: list[dict[str, Any]] = field(default_factory=list)
    invalid_rows: list[dict[str, Any]] = field(default_factory=list)
    non_regular_count: int = 0
    shared_payload: dict[str, Any] = field(default_factory=dict)
    changed: bool = False

    def invalid_history_for(self, game: Mapping[str, Any]) -> bool:
        """A broken row may hide a result, so it blocks only the teams it can affect."""
        teams = {game["home_team"]["id"], game["away_team"]["id"]}
        return any(
            teams.intersection(row["team_ids"])
            or (not row["on_target_date"] and len(row["team_ids"]) < 2)
            for row in self.invalid_rows
        )


def _team_ids(game: Any) -> list[int]:
    ids = []
    for side in ("home", "away"):
        value = game
        for key in ("teams", side, "team", "id"):
            value = value.get(key) if isinstance(value, Mapping) else None
        if isinstance(value, int):
            ids.append(value)
    return ids


def read_slate(payload: Mapping[str, Any], target_date: str) -> Slate:
    """Split one schedule payload so that a broken row cannot stop the other games."""
    slate = Slate()
    by_pk: dict[int, list[dict[str, Any]]] = {}
    shared_dates = []
    for day in payload.get("dates", []):
        kept = []
        for game in day.get("games", []):
            fields = game if isinstance(game, Mapping) else {}
            on_target_date = target_date in (day.get("date"), fields.get("officialDate"))
            game_type = fields.get("gameType")
            if isinstance(game_type, str) and game_type.strip() and game_type != REGULAR_SEASON_GAME_TYPE:
                slate.non_regular_count += on_target_date
                slate.changed = True
                continue
            single = {"dates": [{"games": [game]}]}
            try:
                row = parse_schedule_rows(single)[0]
                normalize_schedule_payload(single)
            except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError) as exc:
                slate.changed = True
                slate.invalid_rows.append(
                    {
                        "game_pk": fields.get("gamePk"),
                        "team_ids": _team_ids(game),
                        "on_target_date": on_target_date,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            kept.append(game)
            if row["official_date"] == target_date or (
                on_target_date and is_not_played(row["status_detail"])
            ):
                by_pk.setdefault(row["game_pk"], []).append(row)
        shared_dates.append({**day, "games": kept})
    slate.shared_payload = {"dates": shared_dates}
    # A make-up game keeps its gamePk: the postponed row must not hide the new one.
    for rows in by_pk.values():
        slate.games.append(next((r for r in rows if not is_not_played(r["status_detail"])), rows[0]))
    slate.games.sort(key=lambda g: (parse_utc(g["scheduled_start_utc"]), g["game_number"], g["game_pk"]))
    return slate


@dataclass(frozen=True, slots=True)
class FrozenGame:
    run: FrozenPredictionRun
    prediction: dict[str, Any]

    @property
    def game_pk(self) -> int:
        return self.prediction["game_identity"]["game_pk"]

    @property
    def created_at_utc(self) -> str:
        return self.prediction["prediction_authority"]["created_at_utc"]


def frozen_games_for_date(
    repository_root: Path, target_date: str | None
) -> tuple[list[FrozenGame], list[str]]:
    """List frozen regular-season Moneyline predictions of one official date (None: all).

    Runs on disk are the authority, so an interrupted command never freezes the
    same game twice. A run that cannot be read is reported, not repaired.
    """
    games: list[FrozenGame] = []
    issues: list[str] = []
    for manifest_path in sorted(
        (repository_root / P50C_REPORT_RELATIVE_PATH / "runs").glob("*/run_manifest.json")
    ):
        try:
            manifest = read_json_object(manifest_path)
            if (
                manifest.get("task_id") != P50C_TASK_ID
                or target_date not in (None, manifest.get("target_date"))
                or manifest.get("run_classification")
                != CLASSIFICATION_PROSPECTIVE_FORWARD_PREDICTION
                or manifest.get("game_type", REGULAR_SEASON_GAME_TYPE) != REGULAR_SEASON_GAME_TYPE
            ):
                continue
            run = load_frozen_prediction_run(manifest_path.parent, data_mode=DATA_MODE_PROSPECTIVE)
        except (OSError, ValueError) as exc:
            issues.append(f"{manifest_path.parent.name}: {type(exc).__name__}: {exc}")
            continue
        games.extend(FrozenGame(run, prediction) for prediction in run.predictions)
    games.sort(key=lambda g: (parse_utc(g.created_at_utc), g.run.run_id))
    return games, issues


def first_by_game_pk(games: Sequence[FrozenGame]) -> dict[int, FrozenGame]:
    first: dict[int, FrozenGame] = {}
    for game in games:
        first.setdefault(game.game_pk, game)
    return first


def _model_source_records(repository_root: Path, target_date: str, game: FrozenGame) -> list[dict]:
    """Read back the source receipts stored with the intake that froze this game."""
    row_id = game.prediction["prediction_authority"].get("p37_prediction_row_id")
    intake = repository_root / P50C_REPORT_RELATIVE_PATH / "intake"
    for path in sorted(intake.glob(f"prospective_pregame_{target_date.replace('-', '')}*.json")):
        payload = read_json_object(path)
        manifest = payload.get("source_manifest", {})
        if manifest.get("fetched_at_utc") == game.created_at_utc and any(
            row.get("p37_prediction_row_id") == row_id for row in payload.get("predictions", [])
        ):
            return list(manifest.get("source_capture_evidence", []))
    return []


def latest_capture_report(repository_root: Path, target_date: str) -> dict[str, Any] | None:
    """Return the newest completed report; each one already carries earlier results."""
    for path in sorted(
        day_directory(repository_root, target_date).glob(f"*/{CAPTURE_REPORT_NAME}"), reverse=True
    ):
        report = read_json_object(path)
        if report.get("status") == STATUS_COMPLETED:
            return report
    return None


def captured_quotes(repository_root: Path, target_date: str) -> list[dict[str, Any]]:
    return [
        row
        for path in sorted(day_directory(repository_root, target_date).glob(f"*/{QUOTE_FILE_NAME}"))
        for row in read_jsonl_objects(path)
    ]


def load_policy(repository_root: Path) -> MarketComparisonPolicy:
    return pair_policy_from_state(
        (repository_root / PAPER_DECISION_REPORT_RELATIVE_PATH / "paper_state.json").read_bytes()
    )


def is_priced(
    prediction: Mapping[str, Any], quotes: Sequence[Mapping[str, Any]], policy: MarketComparisonPolicy
) -> bool:
    """Apply the same quote selection that the x/50 comparison uses."""
    return _select_quote(prediction, quotes, policy=policy)[0] is not None


def _source_failure(exc: BaseException) -> tuple[str, str]:
    """Name a failed quote source; a certificate failure is never worked around."""
    chain: list[BaseException] = []
    current: Any = exc
    while isinstance(current, BaseException) and current not in chain:
        chain.append(current)
        reason = getattr(current, "reason", None)
        current = reason if isinstance(reason, BaseException) else current.__cause__
    detail = f"{type(exc).__name__}: {exc}"
    if len(chain) > 1:
        detail += f" (cause: {type(chain[-1]).__name__})"
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes) and stderr.strip():
        detail += f" ({stderr.decode('utf-8', 'replace').strip()[:300]})"
    is_certificate = any(
        isinstance(item, ssl.SSLCertVerificationError)
        or (
            isinstance(item, subprocess.CalledProcessError)
            and item.returncode in _CURL_CERTIFICATE_EXIT_CODES
        )
        for item in chain
    )
    return (
        REASON_QUOTE_CERTIFICATE_FAILED if is_certificate else REASON_QUOTE_SOURCE_FAILED,
        detail,
    )


def _local_date(item: FrozenGame) -> str:
    start = parse_utc(item.prediction["game_identity"]["scheduled_start_utc"])
    return taipei_date(start).isoformat()


@dataclass(frozen=True, slots=True)
class SlateQuotes:
    """One TSL read for a slate: normalized quotes per Taiwan date, or why it failed."""

    observed: datetime
    failure: tuple[str, str] | None
    acquisitions: Mapping[str, Any]

    def match(self, item: FrozenGame) -> tuple[
        Sequence[Mapping[str, Any]], str | None, tuple[str, str] | None, str | None
    ]:
        """Return this game's (quotes, identity issue, source failure, missing-price detail)."""
        acquisition = self.acquisitions.get(_local_date(item))
        if self.failure is not None:
            return (), None, self.failure, None
        if isinstance(acquisition, Exception):
            if str(acquisition) in _NO_PRICE_STOPS:
                return (), None, None, str(acquisition)
            return (), None, _source_failure(acquisition), None
        quotes, issues = quotes_from_acquisition(acquisition, item.run, reject_ambiguous=True)
        return quotes, issues.get(item.game_pk), None, None

    def rejection(self, item: FrozenGame, source_match_id: str) -> str | None:
        """Say why TSL's own row for this game was unusable, e.g. only one side was priced."""
        normalization = getattr(self.acquisitions.get(_local_date(item)), "normalization", None)
        return next(
            (f"{row.reason}: {row.detail}" for row in getattr(normalization, "rejected_games", ())
             if row.source_game_id == source_match_id),
            None,
        )


def fetch_slate_quotes(repository_root: Path, captures: SourceCaptures, schedule: bytes,
                       games: Sequence[FrozenGame]) -> SlateQuotes:
    """Read TSL once and normalize it against the saved official schedule."""
    captures.purpose = "QUOTE_CAPTURE"
    payloads: dict[str, bytes] = {}

    def fetch_quote_source(url: str) -> bytes:
        payloads[url] = captures.fetch(Request(url))
        return payloads[url]

    failure: tuple[str, str] | None = None
    try:
        TslBlob3rdClient(fetcher=fetch_quote_source).fetch_modern_capture()
    except Exception as exc:  # frozen predictions stay valid without a quote source
        failure = _source_failure(exc)
    # One observation time for the slate: right after the last TSL byte was saved.
    observed = captures.now()
    acquisitions: dict[str, Any] = {}
    if failure is None:
        for local_date in sorted({_local_date(item) for item in games}):
            acquisitions[local_date] = _acquire(
                repository_root, schedule, local_date, observed, payloads)
    return SlateQuotes(observed, failure, acquisitions)


def _acquire(repository_root: Path, schedule: bytes, local_date: str, observed: datetime,
             payloads: Mapping[str, bytes]) -> Any:
    """Normalize the saved payloads for one Taiwan date; an error is kept, not raised."""
    # P32A wants a runtime copy of its inputs; source_captures already holds them.
    with tempfile.TemporaryDirectory() as runtime_root:
        try:
            return acquire_tsl_moneyline_snapshot(
                repository_root=repository_root,
                runtime_root=runtime_root,
                target_date=local_date,
                game_type=REGULAR_SEASON_GAME_TYPE,
                minimum_qualified_games=1,
                clock=lambda: observed,
                schedule_opener=lambda request, timeout: schedule,
                tsl_fetcher=payloads.__getitem__,
            )
        except Exception as exc:
            return exc


def new_game_row(game_pk: Any, identity: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "game_pk": game_pk,
        "game_number": identity.get("game_number"),
        "matchup": f"{identity.get('away_team_code')} @ {identity.get('home_team_code')}",
        "scheduled_start_utc": identity.get("scheduled_start_utc"),
        "frozen": False,
        "frozen_by_this_command": False,
        "run_id": None,
        "excluded_reason": None,
        "priced": False,
        "quote_reason": None,
        "detail": None,
        "decision_at_utc": None,
        "pair": None,
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count games once each; every unfrozen or unpriced game keeps its reason."""

    def count(reasons) -> dict[str, int]:
        return dict(sorted(Counter(str(r).split(" (")[0] for r in reasons).items()))

    return {
        "game_count": len(rows),
        "frozen_count": sum(row["frozen"] for row in rows),
        "newly_frozen_count": sum(row["frozen_by_this_command"] for row in rows),
        "priced_count": sum(row["priced"] for row in rows),
        "excluded_reasons": count(row["excluded_reason"] for row in rows if not row["frozen"]),
        "quote_reasons": count(
            row["quote_reason"] for row in rows if row["frozen"] and not row["priced"]
        ),
    }


def priced_progress(repository_root: Path) -> dict[str, Any]:
    """Read the existing x/50; an unreadable ledger is unknown, never zero."""
    try:
        return get_p50c_forward_summary(repository_root)["priced_regular_season_moneyline"]
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return {
            "game_count": None,
            "required_game_count": MINIMUM_CONCLUSIVE_GAME_COUNT,
            "progress": f"UNKNOWN/{MINIMUM_CONCLUSIVE_GAME_COUNT}",
            "quote_status": f"FORWARD_SUMMARY_FAILED:{type(exc).__name__}",
        }


class _DailyCapture:
    """Mutable state of one command; each game fails or succeeds on its own."""

    def __init__(self, repo: Path, target_date: str, out: Path, captures: SourceCaptures,
                 policy: MarketComparisonPolicy) -> None:
        self.repo = repo
        self.target_date = target_date
        self.out = out
        self.captures = captures
        self.policy = policy
        self.history_start = (date.fromisoformat(target_date) - timedelta(days=HISTORY_DAYS)).isoformat()
        self.previous = {
            row["game_pk"]: row
            for row in (latest_capture_report(repo, target_date) or {}).get("games", [])
        }
        self.slate = Slate()
        self.rows: dict[Any, dict[str, Any]] = {}
        self.issues: list[str] = []

    def load_slate(self) -> None:
        payload, _, _ = fetch_mlb_schedule_data(
            self.history_start, self.target_date, fields=SCHEDULE_FIELDS, opener=self.captures.fetch
        )
        self.slate = read_slate(payload, self.target_date)
        if self.slate.changed:
            # The raw response stays in source_captures; this is what the model read.
            (self.out / "model_schedule.json").write_bytes(self._shared_schedule())
        for game in self.slate.games:
            self.rows[game["game_pk"]] = new_game_row(game["game_pk"], _p52a_game_identity(game))
        for index, broken in enumerate(r for r in self.slate.invalid_rows if r["on_target_date"]):
            key = broken["game_pk"] if isinstance(broken["game_pk"], int) else f"invalid-{index}"
            if key not in self.rows:
                row = self.rows[key] = new_game_row(broken["game_pk"], {})
                row.update(matchup=None, excluded_reason=REASON_ROW_INVALID, detail=broken["error"])
        self.captures.request_limit = daily_request_limit(len(self.slate.games))

    def _shared_schedule(self) -> bytes:
        return json.dumps(self.slate.shared_payload, ensure_ascii=False).encode("utf-8")

    def _model_opener(self, request: Request, timeout: int = 20) -> bytes:
        raw = self.captures.replay(request, timeout)  # verifies this command's own capture
        is_schedule = "/schedule?" in request.full_url
        return self._shared_schedule() if is_schedule and self.slate.changed else raw

    def _preflight_exclusion(self, game: Mapping[str, Any]) -> str | None:
        if is_not_played(game["status_detail"]):
            return REASON_POSTPONED
        if game["final"]:
            return REASON_ALREADY_FINAL
        if parse_utc(game["scheduled_start_utc"]) <= self.captures.now():
            return EXCLUSION_NOT_FUTURE_GAME
        if self.slate.invalid_history_for(game):
            return REASON_TEAM_HISTORY_INVALID
        return None

    def _exclude(self, game: Mapping[str, Any], reason: str, detail: str | None = None) -> None:
        # Once a game has started, keep the pregame reason an earlier run recorded.
        earlier = self.previous.get(game["game_pk"])
        if reason == EXCLUSION_NOT_FUTURE_GAME and earlier and earlier["excluded_reason"]:
            reason, detail = earlier["excluded_reason"], earlier["detail"]
        self.rows[game["game_pk"]].update(excluded_reason=reason, detail=detail)

    def freeze(self) -> dict[int, FrozenGame]:
        already, _ = frozen_games_for_date(self.repo, self.target_date)
        frozen_before = first_by_game_pk(already)
        pending = []
        for game in self.slate.games:
            if game["game_pk"] in frozen_before:
                continue
            reason = self._preflight_exclusion(game)
            if reason is None:
                pending.append(game)
            else:
                self._exclude(game, reason)

        def starters(game: Mapping[str, Any]) -> list[int]:
            return [s["player_id"] for s in (game["home_starter"], game["away_starter"]) if s]

        season = self.target_date[:4]
        failed: dict[int, str] = {}
        for player_id in sorted({pid for game in pending for pid in starters(game)}):
            try:
                fetch_pitcher_game_logs([player_id], season, opener=self.captures.fetch)
            except Exception as exc:  # one starter's source must not stop the other games
                failed[player_id] = f"{type(exc).__name__}: {exc}"
        for game in pending:
            broken = [f"starter {pid}: {failed[pid]}" for pid in starters(game) if pid in failed]
            if broken:
                self._exclude(game, REASON_STARTER_SOURCE_FAILED, "; ".join(broken))
                continue
            try:
                self._freeze_game(game, starters(game))
            except Exception as exc:  # isolate the game; disk state decides below
                self._exclude(game, REASON_FREEZE_FAILED, f"{type(exc).__name__}: {exc}")

        found, self.issues = frozen_games_for_date(self.repo, self.target_date)
        frozen = first_by_game_pk(found)
        for game_pk, item in frozen.items():
            identity = item.prediction["game_identity"]
            row = self.rows.setdefault(game_pk, new_game_row(game_pk, identity))
            row.update(frozen=True, run_id=item.run.run_id, excluded_reason=None, detail=None,
                       frozen_by_this_command=game_pk not in frozen_before)
        return frozen

    def _freeze_game(self, game: Mapping[str, Any], starter_ids: Sequence[int]) -> None:
        paths = tuple(f"/people/{pid}/" for pid in starter_ids)
        evidence = [
            dict(record)
            for record in self.captures.records
            if "/schedule?" in record["url"] or any(path in record["url"] for path in paths)
        ]
        clean_date = self.target_date.replace("-", "")
        result = execute_daily_moneyline_prediction_freeze(
            target_date=self.target_date,
            as_of_utc=format_utc(self.captures.now()),
            repository_root=self.repo,
            output_root=self.repo,
            history_start_date=self.history_start,
            schedule_fields=SCHEDULE_FIELDS,
            game_type=REGULAR_SEASON_GAME_TYPE,
            intake_path=P50C_REPORT_RELATIVE_PATH / "intake"
            / f"prospective_pregame_{clean_date}_{self.out.name}_{game['game_pk']}.json",
            target_game_identity=_p52a_game_identity(game),
            opener=self._model_opener,
            extra_source_manifest={
                "source_capture_evidence": evidence,
                "source_capture_root": self.out.relative_to(self.repo).as_posix(),
                "capture_semantics": "ACTUAL_RECEIPT_AND_PERSIST_BEFORE_INFERENCE",
            },
        )
        if result.exclusions:
            self._exclude(game, result.exclusions[0]["reason"])

    def pair(self, frozen: Mapping[int, FrozenGame]) -> None:
        # The frozen files were just read back, so they exist no later than this.
        freeze_persisted = format_utc(self.captures.now())
        captured = captured_quotes(self.repo, self.target_date)
        not_played = {g["game_pk"] for g in self.slate.games if is_not_played(g["status_detail"])}
        waiting: list[FrozenGame] = []
        for game_pk, item in frozen.items():
            row, earlier = self.rows[game_pk], self.previous.get(game_pk) or {}
            start = parse_utc(item.prediction["game_identity"]["scheduled_start_utc"])
            if is_priced(item.prediction, captured, self.policy):
                row.update(priced=True, pair=earlier.get("pair"),
                           decision_at_utc=earlier.get("decision_at_utc"))
            elif game_pk in not_played:
                row.update(quote_reason=REASON_POSTPONED)
            elif start <= self.captures.now():
                row.update(quote_reason=earlier.get("quote_reason") or REASON_NOT_PREGAME,
                           detail=earlier.get("detail") if earlier.get("quote_reason") else None)
            else:
                waiting.append(item)
        if not waiting:
            return
        waiting.sort(key=lambda item: item.prediction["game_identity"]["scheduled_start_utc"])

        prices = fetch_slate_quotes(self.repo, self.captures, self._shared_schedule(), waiting)
        for item in waiting:
            row = self.rows[item.game_pk]
            try:
                self._pair_game(item, row, freeze_persisted, prices)
            except Exception as exc:  # one malformed pair must not stop the others
                row.update(quote_reason=REASON_PAIRING_FAILED, detail=f"{type(exc).__name__}: {exc}")

    def _pair_game(self, item: FrozenGame, row: dict[str, Any], freeze_persisted: str,
                   prices: SlateQuotes) -> None:
        quotes, issue, source_failure, missing_detail = prices.match(item)
        decision = format_utc(self.captures.now())
        records = [
            *_model_source_records(self.repo, self.target_date, item),
            *(r for r in self.captures.records if r["purpose"] == "QUOTE_CAPTURE"),
        ]
        pair = assess_matched_quote(
            item.prediction, quotes, issue=issue, source_records=records,
            freeze_persisted_at_utc=freeze_persisted, decision_at_utc=decision, policy=self.policy,
        )
        row.update(decision_at_utc=decision, pair=pair, detail=None, quote_reason=None)
        if pair["paired_pregame_eligible"]:
            quote, _ = _select_quote(item.prediction, quotes, policy=self.policy)
            with (self.out / QUOTE_FILE_NAME).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(quote, ensure_ascii=False, sort_keys=True) + "\n")
            row["priced"] = True
        elif pair["status"] == REASON_QUOTE_MISSING and source_failure is not None:
            row["quote_reason"], row["detail"] = source_failure
        else:
            row.update(quote_reason=pair["status"], detail=missing_detail)


def capture_daily_slate(
    *,
    repository_root: str | Path,
    target_date: str | None = None,
    clock: Clock = lambda: datetime.now(UTC),
    transport=bounded_public_get,
) -> dict[str, Any]:
    """Freeze and price every regular-season game of one MLB official date."""
    repo = Path(repository_root).resolve()
    now = clock()
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("CAPTURE_CLOCK_MUST_BE_AWARE")
    today = taipei_date(now)
    target = today if target_date is None else date.fromisoformat(target_date)
    # US night games of yesterday's official date can still be unplayed in Taipei.
    if not today - timedelta(days=1) <= target < today + timedelta(days=P32A_MAX_TARGET_DATE_OFFSET_DAYS):
        raise ValueError("DAILY_TARGET_DATE_OUT_OF_RANGE")
    target_text = target.isoformat()
    policy = load_policy(repo)
    out = day_directory(repo, target_text) / batch_stamp(now)
    captures = SourceCaptures(out, clock=clock, transport=transport,
                              request_limit=SCHEDULE_REQUESTS_PER_SLATE)
    daily = _DailyCapture(repo, target_text, out, captures, policy)
    out.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema_version": DAILY_CAPTURE_SCHEMA,
        "target_date": target_text,
        "started_at_utc": format_utc(now),
        "status": STATUS_COMPLETED,
        "error": None,
        "policy": policy.to_payload(),
    }
    try:
        daily.load_slate()
        daily.pair(daily.freeze())
    except Exception as exc:  # always leave a report that says why nothing was completed
        report.update(status=STATUS_BLOCKED, error=f"{type(exc).__name__}: {exc}")
    rows = list(daily.rows.values())
    report.update(
        summarize_rows(rows),
        games=rows,
        non_regular_season_game_count=daily.slate.non_regular_count,
        invalid_schedule_rows=daily.slate.invalid_rows,
        unreadable_runs=daily.issues,
        request_count=len(captures.records),
        request_limit=captures.request_limit,
        source_captures=captures.records,
        priced_regular_season_moneyline=priced_progress(repo),
    )
    with (out / CAPTURE_REPORT_NAME).open("xb") as handle:
        handle.write(_json(report))
    return report


REASON_LABELS = {
    EXCLUSION_NOT_FUTURE_GAME: "已開賽",
    REASON_ALREADY_FINAL: "已結束",
    REASON_POSTPONED: "延賽或取消",
    "OFFICIAL_STARTER_IDENTITY_UNAVAILABLE": "先發未公布",
    "INSUFFICIENT_SAME_SEASON_STARTER_HISTORY": "先發本季不足 2 次先發",
    "STARTER_ERA_OUTS_ZERO": "先發沒有出局數紀錄",
    "INSUFFICIENT_RECENT_GAMES_HISTORY": "球隊當季不足 10 場",
    REASON_ROW_INVALID: "官方賽程資料壞掉",
    REASON_TEAM_HISTORY_INVALID: "球隊有一筆賽程資料壞掉",
    REASON_STARTER_SOURCE_FAILED: "先發紀錄抓取失敗",
    REASON_FREEZE_FAILED: "凍結失敗",
    REASON_PAIRING_FAILED: "配對失敗",
    REASON_QUOTE_MISSING: "台彩沒有這場報價",
    REASON_NOT_PREGAME: "已開賽，來不及配對",
    REASON_QUOTE_SOURCE_FAILED: "台彩來源失敗",
    REASON_QUOTE_CERTIFICATE_FAILED: "台彩來源 HTTPS 憑證驗證失敗",
    "QUOTE_STALE_BEFORE_START": "報價過舊",
    "QUOTE_OFFICIAL_CROSSWALK_AMBIGUOUS": "同隊兩場時間太近，分不出是哪一場",
    "QUOTE_IDENTITY_MISMATCH": "報價與凍結場次不符",
    "MODEL_CAPTURE_EVIDENCE_MISSING": "凍結時沒有保存來源收件紀錄",
    "CAPTURE_REPORT_MISSING": "沒有賽前抓取報告",
}


def format_reasons(reasons: Mapping[str, int], extra: Mapping[str, str] = {}) -> str:
    labels = {**REASON_LABELS, **extra}
    return "、".join(f"{labels.get(code, code)} {count}" for code, count in reasons.items())


def format_daily_lines(report: Mapping[str, Any]) -> list[str]:
    """Render slate counts, reasons and the x/50 progress as short lines."""
    if report.get("error") and not report["game_count"]:
        return [f"{report['target_date']}（MLB 官方日期）沒有完成：{report['error']}"]
    is_capture = report["schema_version"] == DAILY_CAPTURE_SCHEMA
    lines = [
        f"{report['target_date']}（MLB 官方日期）例行賽：{report['game_count']} 場",
        f"已凍結預測：{report['frozen_count']} 場"
        + (f"（這次新增 {report['newly_frozen_count']}）" if is_capture else ""),
        f"有合格賽前賠率：{report['priced_count']} 場",
    ]
    if report["excluded_reasons"]:
        count = report["game_count"] - report["frozen_count"]
        lines.append(f"沒有凍結：{count} 場（{format_reasons(report['excluded_reasons'])}）")
    if report["quote_reasons"]:
        count = report["frozen_count"] - report["priced_count"]
        lines.append(f"已凍結但沒有合格賠率：{count} 場（{format_reasons(report['quote_reasons'])}）")
    if report.get("non_regular_season_game_count"):
        lines.append(f"非例行賽：{report['non_regular_season_game_count']} 場，不處理也不計入")
    lines.extend(f"讀不到的凍結紀錄：{issue}" for issue in report.get("unreadable_runs", ()))
    lines.append(f"目前進度（已結算且有賠率）：{report['priced_regular_season_moneyline']['progress']}")
    if report.get("error"):
        lines.append(f"沒有完成：{report['error']}")
    return lines


__all__ = (
    "DAILY_CAPTURE_RELATIVE_PATH",
    "DAILY_CAPTURE_SCHEMA",
    "QUOTE_REQUESTS_PER_SLATE",
    "SCHEDULE_REQUESTS_PER_SLATE",
    "STARTER_REQUESTS_PER_GAME",
    "STATUS_BLOCKED",
    "STATUS_COMPLETED",
    "capture_daily_slate",
    "daily_request_limit",
    "format_daily_lines",
    "frozen_games_for_date",
)
