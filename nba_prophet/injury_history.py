"""Manual, audited backfill of official NBA injury-report PDFs.

This module never runs at launch. The UI calls :func:`backfill_injury_reports`
only when the user presses the backfill button. It writes a *separate* history
file; ``historical_data.csv`` is never modified.

A report is usable for a game only when its printed timestamp is at or before
that game's printed tip time. If no such report exists, the game is recorded as
missing rather than receiving fabricated zero-injury columns.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .config import Settings, SETTINGS
from .teams import TEAMS, resolve_team

PDF_BASE = "https://ak-static.cms.nba.com/referee/injury"

# Ordered newest-to-oldest. The parser reads the real timestamp printed inside
# the PDF, so a successful earlier report is only used when it is genuinely
# before the game.
CANDIDATE_TIMES = (
    "05PM", "04PM", "03PM", "02PM", "01PM", "11AM", "08_45AM", "05_45AM",
)

INJURY_HISTORY_COLUMNS = [
    "game_id", "date", "home_team", "away_team", "team_side", "team",
    "player", "status", "status_bucket", "reason", "game_time",
    "report_timestamp", "report_url", "source_hash", "parsed_at",
]

INJURY_FEATURE_COLUMNS = [
    "home_inj_out", "home_inj_doubtful", "home_inj_questionable", "home_inj_probable",
    "home_inj_listed", "home_inj_report_available",
    "away_inj_out", "away_inj_doubtful", "away_inj_questionable", "away_inj_probable",
    "away_inj_listed", "away_inj_report_available",
]

STATUS_BUCKETS = ("out", "doubtful", "questionable", "probable")
_STATUS_LOOKUP = {
    "out": "out", "doubtful": "doubtful", "questionable": "questionable", "probable": "probable",
}
_HEADER_LINES = {
    "game date", "game time", "matchup", "team", "player name",
    "current status", "reason",
}
_MATCHUP_RE = re.compile(r"^([A-Z]{2,4})@([A-Z]{2,4})$")
_PLAYER_RE = re.compile(r"^[\w'’.-]+,\s*[A-Za-z]")
_REPORT_TIME_RE = re.compile(
    r"Injury Report:\s*(\d{2})/(\d{2})/(\d{2})\s+(\d{1,2}):(\d{2})\s*(AM|PM)",
    re.IGNORECASE,
)
_GAME_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})\s*\(ET\)$", re.IGNORECASE)
_TEAM_NAMES = {team.name.upper(): team for team in TEAMS}

# Historical PDFs used a few abbreviations that differ from the current registry.
_PDF_ABBREVIATIONS = {
    "NOP": "NO", "NO": "NO", "GSW": "GS", "UTA": "UTAH", "SAS": "SA",
    "WAS": "WSH", "BRK": "BKN", "CHO": "CHA", "NYK": "NY", "PHO": "PHX",
}


@dataclass
class InjuryEntry:
    matchup: str
    game_time: str
    team_name: str
    team_abbreviation: str
    player: str
    status: str
    status_bucket: str
    reason: str = ""


@dataclass
class InjuryReport:
    day: date
    timestamp: datetime | None
    url: str
    source_hash: str
    entries: list[InjuryEntry] = field(default_factory=list)
    game_times: dict[tuple[str, str], str] = field(default_factory=dict)


Progress = Callable[[str], None]


def candidate_urls(day: date) -> list[str]:
    """Known official filename variants for one game date."""
    stem = day.isoformat()
    return [f"{PDF_BASE}/Injury-Report_{stem}_{stamp}.pdf" for stamp in CANDIDATE_TIMES]


def _status_bucket(status: str) -> str:
    low = status.strip().lower()
    for key in STATUS_BUCKETS:
        if low.startswith(key):
            return _STATUS_LOOKUP[key]
    return "other"


def _parse_report_timestamp(text: str) -> datetime | None:
    match = _REPORT_TIME_RE.search(text)
    if not match:
        return None
    month, day, short_year, hour, minute, meridiem = match.groups()
    hour12 = int(hour) % 12
    if meridiem.upper() == "PM":
        hour12 += 12
    try:
        return datetime(2000 + int(short_year), int(month), int(day), hour12, int(minute))
    except ValueError:
        return None


def _game_datetime(day: date, value: str, reference: datetime | None = None) -> datetime | None:
    """Resolve the PDF's AM/PM-less tip time against the printed report time.

    NBA tip times are almost always afternoon/evening. A morning report makes
    an ambiguous ``06:30 (ET)`` clearly 6:30 PM, while an afternoon report
    rules out any candidate before it.
    """
    match = _GAME_TIME_RE.match(value.strip())
    if not match:
        return None
    hour, minute = (int(part) for part in match.groups())
    base = hour % 12
    candidates = [base, base + 12] if base != 12 else [12, 0]
    if reference is not None:
        after = [
            datetime(day.year, day.month, day.day, candidate, minute)
            for candidate in candidates
            if datetime(day.year, day.month, day.day, candidate, minute) >= reference
        ]
        if after:
            return min(after)
    hour24 = base + 12 if base != 12 else 12
    try:
        return datetime(day.year, day.month, day.day, hour24, minute)
    except ValueError:
        return None


def parse_report_text(text: str) -> tuple[datetime | None, list[InjuryEntry], dict[tuple[str, str], str]]:
    """Parse the deterministic text layout used by the official NBA PDFs."""
    timestamp = _parse_report_timestamp(text)
    entries: list[InjuryEntry] = []
    game_times: dict[tuple[str, str], str] = {}
    matchup: tuple[str, str] | None = None
    team = None
    pending_player = ""
    active: InjuryEntry | None = None
    pending_time = ""

    for raw in text.splitlines():
        line = raw.strip()
        low = line.lower()
        # Repeated headers and page breaks do NOT start a new time group — the
        # PDF carries the same tip time across them. Only a new "Game Time"
        # line below starts a new group.
        if not line or low.startswith("injury report:") or low in _HEADER_LINES:
            continue
        if low.startswith("page ") and " of " in low:
            continue

        matched = _MATCHUP_RE.match(line)
        if matched:
            matchup = (matched.group(1).upper(), matched.group(2).upper())
            away_team = _resolve_pdf_abbreviation(matchup[0])
            home_team = _resolve_pdf_abbreviation(matchup[1])
            matchup_key = (
                (away_team.abbreviation, home_team.abbreviation)
                if away_team and home_team else matchup
            )
            # The PDF prints one "Game Time" line followed by every matchup at
            # that time. Keep it until a new time line or page header arrives.
            game_times[matchup_key] = pending_time
            team = None
            pending_player = ""
            active = None
            continue

        if _GAME_TIME_RE.match(line):
            pending_time = line
            continue

        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", line):
            continue

        if line.upper() in _TEAM_NAMES:
            team = _TEAM_NAMES[line.upper()]
            pending_player = ""
            active = None
            continue

        bucket = _status_bucket(line) if low in _STATUS_LOOKUP else ""
        if bucket:
            if pending_player and team and matchup:
                active = InjuryEntry(
                    matchup=f"{matchup[0]}@{matchup[1]}",
                    game_time=game_times.get(matchup, ""),
                    team_name=team.name,
                    team_abbreviation=team.abbreviation,
                    player=pending_player,
                    status=line,
                    status_bucket=bucket,
                )
                entries.append(active)
            pending_player = ""
            continue

        if _PLAYER_RE.match(line) and team:
            pending_player = line
            active = None
            continue

        if active is not None:
            active.reason = f"{active.reason} {line}".strip()

    return timestamp, entries, game_times


def _pdf_text(content: bytes) -> str:
    import fitz  # imported lazily so app startup never needs a PDF dependency

    with fitz.open(stream=content, filetype="pdf") as document:
        return "\n".join(page.get_text() for page in document)


def _fetch(url: str, settings: Settings) -> bytes | None:
    import requests

    try:
        response = requests.get(url, timeout=settings.http_timeout)
    except Exception:
        return None
    if response.status_code != 200:
        return None
    if "pdf" not in response.headers.get("content-type", "").lower():
        return None
    return response.content


def fetch_reports_for_date(
    day: date,
    settings: Settings = SETTINGS,
    fetcher: Callable[[str, Settings], bytes | None] | None = None,
) -> list[InjuryReport]:
    """Fetch enough real reports to cover the earliest game on ``day``.

    The printed report timestamp, not the filename, decides usability.
    """
    get = fetcher or _fetch
    reports: list[InjuryReport] = []
    for url in candidate_urls(day):
        content = get(url, settings)
        if not content:
            continue
        text = _pdf_text(content)
        timestamp, entries, game_times = parse_report_text(text)
        reports.append(
            InjuryReport(
                day=day,
                timestamp=timestamp,
                url=url,
                source_hash=hashlib.sha256(content).hexdigest(),
                entries=entries,
                game_times=game_times,
            )
        )
        published = [
            resolved
            for value in game_times.values()
            if (resolved := _game_datetime(day, value, timestamp)) is not None
        ]
        earliest = min(published) if published else None
        if timestamp is None or earliest is None or timestamp <= earliest:
            break
    return reports


def _resolve_pdf_abbreviation(value: str):
    key = value.strip().upper()
    return resolve_team(abbreviation=_PDF_ABBREVIATIONS.get(key, key))


def _history_game_index(history: pd.DataFrame) -> dict[tuple[str, str, str], str]:
    index: dict[tuple[str, str, str], str] = {}
    if history.empty:
        return index
    for _, row in history.iterrows():
        home = resolve_team(str(row.get("home_team") or ""))
        away = resolve_team(str(row.get("away_team") or ""))
        if not home or not away:
            continue
        day = str(row.get("date") or "")[:10]
        index[(day, home.abbreviation, away.abbreviation)] = str(row.get("espn_id") or "")
    return index


def _choose_report(
    reports: list[InjuryReport],
    day: date,
    home_abbrev: str,
    away_abbrev: str,
) -> InjuryReport | None:
    usable: list[tuple[datetime, InjuryReport]] = []
    for report in reports:
        if report.timestamp is None:
            continue
        tip = _game_datetime(
            day,
            report.game_times.get((away_abbrev, home_abbrev), ""),
            report.timestamp,
        )
        if tip is not None and report.timestamp <= tip:
            usable.append((report.timestamp, report))
    return max(usable, key=lambda item: item[0])[1] if usable else None


def _rows_for_game(
    report: InjuryReport,
    game_id: str,
    day: date,
    home,
    away,
    parsed_at: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for side, team in (("home", home), ("away", away)):
        entries = [entry for entry in report.entries if entry.team_abbreviation == team.abbreviation]
        if not entries:
            entries = [InjuryEntry("", "", team.name, team.abbreviation, "", "none listed", "none")]
        for entry in entries:
            rows.append({
                "game_id": game_id,
                "date": day.isoformat(),
                "home_team": home.name,
                "away_team": away.name,
                "team_side": side,
                "team": team.name,
                "player": entry.player,
                "status": entry.status,
                "status_bucket": entry.status_bucket,
                "reason": entry.reason,
                "game_time": report.game_times.get(
                    (away.abbreviation, home.abbreviation), entry.game_time
                ),
                "report_timestamp": report.timestamp.isoformat() if report.timestamp else "",
                "report_url": report.url,
                "source_hash": report.source_hash,
                "parsed_at": parsed_at,
            })
    return rows


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_backfill_state(settings: Settings = SETTINGS) -> dict[str, Any]:
    path = settings.injury_backfill_state_file
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return state if isinstance(state, dict) else {}


def save_backfill_state(state: dict[str, Any], settings: Settings = SETTINGS) -> None:
    path = settings.injury_backfill_state_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _merge_rows(existing: pd.DataFrame, fresh: list[dict[str, Any]]) -> tuple[pd.DataFrame, int]:
    if not fresh:
        return existing, 0
    incoming = pd.DataFrame(fresh)
    if existing.empty:
        return incoming[INJURY_HISTORY_COLUMNS], len(incoming)
    seen = set(
        zip(
            existing.get("game_id", pd.Series(dtype=str)).astype(str),
            existing.get("team_side", pd.Series(dtype=str)).astype(str),
            existing.get("player", pd.Series(dtype=str)).astype(str),
            existing.get("report_url", pd.Series(dtype=str)).astype(str),
        )
    )
    novel = [
        row for row in fresh
        if (str(row["game_id"]), row["team_side"], row["player"], row["report_url"]) not in seen
    ]
    if not novel:
        return existing, 0
    combined = pd.concat([existing, pd.DataFrame(novel)], ignore_index=True)
    combined = combined.drop_duplicates(subset=INJURY_HISTORY_COLUMNS, keep="last")
    return combined[INJURY_HISTORY_COLUMNS], max(len(combined) - len(existing), 0)


def load_injury_history(settings: Settings = SETTINGS) -> pd.DataFrame:
    path = settings.injury_history_file
    if not path.exists():
        return pd.DataFrame(columns=INJURY_HISTORY_COLUMNS)
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=INJURY_HISTORY_COLUMNS)


def backfill_injury_reports(
    start: date,
    end: date,
    history: pd.DataFrame,
    settings: Settings = SETTINGS,
    progress: Progress | None = None,
    replace_existing: bool = False,
    resume: bool = True,
    max_days: int | None = None,
    fetcher: Callable[[str, Settings], bytes | None] | None = None,
) -> dict[str, Any]:
    """Fetch and parse real dated reports for games in ``[start, end]``.

    Manual-only. Completed dates are recorded after every date, so a later run
    resumes instead of re-fetching from the first day. ``max_days`` bounds one
    click so a long backfill never outlives the browser connection. Existing
    rows are never overwritten unless ``replace_existing`` is explicitly set.
    """
    if end < start:
        raise ValueError("End date must be on or after start date")
    report = progress or (lambda _: None)
    settings.ensure_dirs()
    path = settings.injury_history_file
    state_path = settings.injury_backfill_state_file
    existing = load_injury_history(settings)
    state = load_backfill_state(settings)

    if replace_existing:
        if path.exists():
            backup = path.with_name(
                f"{path.stem}.backup_{datetime.now():%Y%m%d_%H%M%S}.bak"
            )
            shutil.copy2(path, backup)
        if state_path.exists():
            shutil.copy2(
                state_path,
                state_path.with_name(
                    f"{state_path.stem}.backup_{datetime.now():%Y%m%d_%H%M%S}.bak"
                ),
            )
        existing = pd.DataFrame(columns=INJURY_HISTORY_COLUMNS)
        state = {}

    game_index = _history_game_index(history)
    by_day: dict[date, list[tuple[str, str, str]]] = {}
    for (day_text, home_abbrev, away_abbrev), game_id in game_index.items():
        try:
            day = date.fromisoformat(day_text)
        except ValueError:
            continue
        if start <= day <= end:
            by_day.setdefault(day, []).append((game_id, home_abbrev, away_abbrev))

    days = sorted(by_day)

    def _is_done(day: date) -> bool:
        previous = state.get(day.isoformat())
        return (
            resume
            and isinstance(previous, dict)
            and previous.get("status") in {"completed", "no_report"}
        )

    skipped_days = [day for day in days if _is_done(day)]
    pending_days = [day for day in days if not _is_done(day)]
    run_days = pending_days[:max_days] if max_days else pending_days
    remaining_days = len(pending_days) - len(run_days)
    positions = {day: index for index, day in enumerate(days, 1)}

    added = 0
    mapped_games = missing_games = failed_days = unmapped_matchups = 0
    resumed_days = len(skipped_days)
    for day in skipped_days:
        previous = state[day.isoformat()]
        mapped_games += int(previous.get("mapped_games", 0) or 0)
        missing_games += int(previous.get("missing_games", 0) or 0)
    processed_at = datetime.now(timezone.utc).isoformat()

    if skipped_days:
        report(f"Skipping {len(skipped_days)} already-completed date(s)")
    if remaining_days:
        report(
            f"This run covers {len(run_days)} date(s); {remaining_days} more "
            "will be picked up next time you click Backfill."
        )

    # One backup for the whole run, taken before any incremental writes.
    if path.exists() and not replace_existing:
        backup = path.with_name(
            f"{path.stem}.backup_{datetime.now():%Y%m%d_%H%M%S}.bak"
        )
        shutil.copy2(path, backup)

    for day in run_days:
        key = day.isoformat()
        number = positions[day]
        report(f"Injury reports {number}/{len(days)}: {key}")
        day_rows: list[dict[str, Any]] = []
        day_mapped = 0
        day_missing = 0
        day_unmapped = 0
        report_urls: list[str] = []
        mapped_ids: list[str] = []
        missing_ids: list[str] = []

        fetch_failed = False
        try:
            reports = fetch_reports_for_date(day, settings, fetcher=fetcher)
        except Exception:
            reports = []
            fetch_failed = True
        report_urls = [item.url for item in reports]

        if not reports:
            failed_days += 1
            day_missing = len(by_day[day])
            missing_ids = [game_id for game_id, _, _ in by_day[day]]
            # A genuine fetch failure is retried on the next run; a date whose
            # PDFs genuinely do not exist is skipped (re-fetching cannot help).
            status = "failed" if fetch_failed else "no_report"
        else:
            for game_id, home_abbrev, away_abbrev in by_day[day]:
                chosen = _choose_report(reports, day, home_abbrev, away_abbrev)
                if chosen is None:
                    day_missing += 1
                    day_unmapped += 1
                    missing_ids.append(game_id)
                    continue
                home = resolve_team(abbreviation=home_abbrev)
                away = resolve_team(abbreviation=away_abbrev)
                if not home or not away:
                    day_missing += 1
                    missing_ids.append(game_id)
                    continue
                day_rows.extend(_rows_for_game(chosen, game_id, day, home, away, processed_at))
                mapped_ids.append(game_id)
                day_mapped += 1
            status = "completed"

        # Persist this date's rows BEFORE marking it complete. An interruption
        # between the two leaves the date uncompleted, so a later run safely
        # re-fetches it; merge dedup prevents duplicate rows either way.
        if day_rows:
            existing, day_added = _merge_rows(existing, day_rows)
            added += day_added
            if day_added:
                _atomic_csv(path, existing)

        state[key] = {
            "status": status,
            "mapped_games": day_mapped,
            "missing_games": day_missing,
            "report_urls": report_urls,
            "mapped_game_ids": mapped_ids,
            "missing_game_ids": missing_ids,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }
        save_backfill_state(state, settings)
        mapped_games += day_mapped
        missing_games += day_missing
        unmapped_matchups += day_unmapped

    state["_last_run"] = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "mapped_games": mapped_games,
        "missing_games": missing_games,
        "rows_added": added,
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }
    save_backfill_state(state, settings)

    total_games = mapped_games + missing_games
    coverage = (mapped_games / total_games * 100.0) if total_games else 0.0
    message = (
        f"Mapped {mapped_games}/{total_games} game(s) to real pre-game injury reports "
        f"({coverage:.1f}% coverage). Added {added} audited row(s); "
        f"{missing_games} game(s) left unverified and {failed_days} date(s) had no usable PDF."
    )
    if resumed_days:
        message += f" Skipped {resumed_days} already-completed date(s)."
    if remaining_days:
        message += (
            f" This run stopped at {remaining_days} date(s) still pending; "
            "click Backfill again to continue from there."
        )
    else:
        message += " All dates in this range are finished."
    return {
        "days_scanned": len(days),
        "days_run": len(run_days),
        "remaining_days": remaining_days,
        "resumed_days": resumed_days,
        "mapped_games": mapped_games,
        "missing_games": missing_games,
        "unmapped_matchups": unmapped_matchups,
        "failed_days": failed_days,
        "rows_added": added,
        "coverage_pct": round(coverage, 1),
        "file": str(path),
        "message": message,
    }


def repair_injury_gaps(
    start: date,
    end: date,
    history: pd.DataFrame,
    settings: Settings = SETTINGS,
    progress: Progress | None = None,
    max_dates: int | None = None,
    retry_repaired: bool = False,
    fetcher: Callable[[str, Settings], bytes | None] | None = None,
) -> dict[str, Any]:
    """Recover games the old tip-time parser skipped, using stored PDF URLs.

    Only dates recorded with ``missing_games`` are revisited, and only the
    exact URLs already saved in the state file are fetched — one request per
    stored report instead of scanning every candidate filename again. A date
    is attempted once and marked ``repaired_at``; even if some games remain
    unrecoverable it is never re-fetched unless ``retry_repaired`` is set.
    """
    if end < start:
        raise ValueError("End date must be on or after start date")
    report = progress or (lambda _: None)
    get = fetcher or _fetch
    settings.ensure_dirs()
    path = settings.injury_history_file
    state = load_backfill_state(settings)
    existing = load_injury_history(settings)

    game_index = _history_game_index(history)
    by_day: dict[date, list[tuple[str, str, str]]] = {}
    for (day_text, home_abbrev, away_abbrev), game_id in game_index.items():
        try:
            day = date.fromisoformat(day_text)
        except ValueError:
            continue
        if start <= day <= end:
            by_day.setdefault(day, []).append((game_id, home_abbrev, away_abbrev))

    targets = []
    for day in sorted(by_day):
        entry = state.get(day.isoformat())
        if not isinstance(entry, dict) or int(entry.get("missing_games", 0) or 0) <= 0:
            continue
        if not retry_repaired and entry.get("repaired_at"):
            continue
        targets.append(day)
    run_days = targets[:max_dates] if max_dates else targets

    if path.exists():
        backup = path.with_name(
            f"{path.stem}.repair_{datetime.now():%Y%m%d_%H%M%S}.bak"
        )
        shutil.copy2(path, backup)

    known_ids = set()
    if "game_id" in existing.columns:
        known_ids = set(existing["game_id"].astype(str))
    added = 0
    recovered_games = 0
    failed_dates = 0
    parsed_at = datetime.now(timezone.utc).isoformat()

    for number, day in enumerate(run_days, 1):
        key = day.isoformat()
        entry = state[key]
        report(f"Repairing gaps {number}/{len(run_days)}: {key}")
        reports: list[InjuryReport] = []
        for url in entry.get("report_urls", []):
            try:
                content = get(url, settings)
            except Exception:
                content = None
            if not content:
                continue
            try:
                text = _pdf_text(content)
                timestamp, entries, game_times = parse_report_text(text)
            except Exception:
                continue
            reports.append(
                InjuryReport(
                    day=day,
                    timestamp=timestamp,
                    url=url,
                    source_hash=hashlib.sha256(content).hexdigest(),
                    entries=entries,
                    game_times=game_times,
                )
            )
        if not reports:
            # No saved URL, or every saved PDF was unreadable. Mark the date as
            # handled so a future click does not retry it forever.
            failed_dates += 1
            entry["repaired_at"] = datetime.now(timezone.utc).isoformat()
            save_backfill_state(state, settings)
            continue

        day_rows: list[dict[str, Any]] = []
        mapped_ids: list[str] = []
        still_missing: list[str] = []
        for game_id, home_abbrev, away_abbrev in by_day[day]:
            if game_id in known_ids:
                continue
            chosen = _choose_report(reports, day, home_abbrev, away_abbrev)
            if chosen is None:
                still_missing.append(game_id)
                continue
            home = resolve_team(abbreviation=home_abbrev)
            away = resolve_team(abbreviation=away_abbrev)
            if not home or not away:
                still_missing.append(game_id)
                continue
            day_rows.extend(_rows_for_game(chosen, game_id, day, home, away, parsed_at))
            mapped_ids.append(game_id)
            known_ids.add(game_id)
            recovered_games += 1

        if day_rows:
            existing, day_added = _merge_rows(existing, day_rows)
            added += day_added
            if day_added:
                _atomic_csv(path, existing)

        entry["mapped_games"] = int(entry.get("mapped_games", 0) or 0) + len(mapped_ids)
        entry["missing_games"] = len(still_missing)
        entry["mapped_game_ids"] = list(entry.get("mapped_game_ids", [])) + mapped_ids
        entry["missing_game_ids"] = still_missing
        entry["repaired_at"] = datetime.now(timezone.utc).isoformat()
        save_backfill_state(state, settings)

    # Count what is actually left in the saved state, after this run's updates.
    remaining = sum(
        1
        for day in targets
        if int(state.get(day.isoformat(), {}).get("missing_games", 0) or 0) > 0
        and not state.get(day.isoformat(), {}).get("repaired_at")
    )
    skipped = len(targets) - len(run_days)
    message = (
        f"Recovered {recovered_games} game(s) from {len(run_days)} date(s) with gaps; "
        f"added {added} audited row(s). {failed_dates} date(s) could not be re-read."
    )
    if remaining or skipped:
        message += (
            f" {remaining + skipped} date(s) still pending — click Repair gaps again."
        )
    else:
        message += " All gap dates in this range are finished."
    return {
        "dates_run": len(run_days),
        "remaining_dates": remaining + skipped,
        "recovered_games": recovered_games,
        "rows_added": added,
        "failed_dates": failed_dates,
        "file": str(path),
        "message": message,
    }


def attach_injury_columns(frame: pd.DataFrame, settings: Settings = SETTINGS) -> pd.DataFrame:
    """Merge audited historical injury counts without touching the source CSV."""
    out = frame.copy()
    for column in INJURY_FEATURE_COLUMNS:
        out[column] = 0.0
    history = load_injury_history(settings)
    if history.empty or "game_id" not in history.columns:
        return out

    history["game_id"] = history["game_id"].astype(str)
    history["status_bucket"] = history["status_bucket"].fillna("").astype(str).str.lower()
    history["team_side"] = history["team_side"].fillna("").astype(str).str.lower()
    history["player"] = history["player"].fillna("").astype(str).str.strip()

    for game_id, group in history.groupby("game_id"):
        target = out.index[out["espn_id"].astype(str) == game_id]
        if len(target) == 0:
            continue
        for side in ("home", "away"):
            side_rows = group[group["team_side"] == side]
            prefix = f"{side}_inj_"
            out.loc[target, f"{prefix}report_available"] = 1.0 if len(side_rows) else 0.0
            listed = int((side_rows["player"] != "").sum())
            out.loc[target, f"{prefix}listed"] = float(listed)
            for bucket in STATUS_BUCKETS:
                count = int((side_rows["status_bucket"] == bucket).sum())
                out.loc[target, f"{prefix}{bucket}"] = float(count)
    return out
