"""Manual, audited player boxscores and real injury-severity features.

No launch-time network. Every PPG is computed only from games that ended
strictly before the target game, so no target-night boxscore can leak into a
prediction or a training row.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .config import Settings, SETTINGS
from .injury_history import load_injury_history
from .logging_setup import get_logger
from .teams import resolve_team
from .utils import to_num

log = get_logger("player_logs")

PLAYER_LOG_COLUMNS = [
    "game_id", "date", "season", "team", "player_id", "player_name",
    "points", "minutes", "did_not_play",
]
SEVERITY_COLUMNS = (
    "home_missing_ppg", "away_missing_ppg",
    "home_missing_ppg_weighted", "away_missing_ppg_weighted",
    "home_star_out", "away_star_out",
    "home_ppg_known", "away_ppg_known",
)
STATUS_WEIGHTS = {"out": 1.0, "doubtful": 0.5, "questionable": 0.25, "probable": 0.1}
PPG_WINDOW = 10
MIN_PRIOR_GAMES = 3
STAR_PPG = 20.0
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
Progress = Callable[[str], None]

PlayerFetcher = Callable[[str], dict[str, Any] | None]


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def normalize_player_name(value: Any) -> str:
    """Normalize 'Last, First' and 'First Last' to one comparable form."""
    text = _text(value)
    if "," in text:
        last, first = (part.strip() for part in text.split(",", 1))
        text = f"{first} {last}"
    parts = [
        part for part in re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
        if part not in _SUFFIXES
    ]
    return " ".join(parts)


def _team_key(value: Any) -> tuple[str, str]:
    team = resolve_team(_text(value))
    if team:
        return (team.name, team.id)
    return (_text(value).lower(), "")


def _date_only(value: Any) -> date | None:
    try:
        return date.fromisoformat(_text(value)[:10])
    except ValueError:
        return None


def status_bucket(status: Any) -> str:
    low = _text(status).lower()
    for bucket in STATUS_WEIGHTS:
        if low.startswith(bucket):
            return bucket
    return ""


def load_player_logs(settings: Settings = SETTINGS) -> pd.DataFrame:
    path = settings.player_logs_file
    if not path.exists():
        return pd.DataFrame(columns=PLAYER_LOG_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=PLAYER_LOG_COLUMNS)
    for column in PLAYER_LOG_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0
    return frame[PLAYER_LOG_COLUMNS]


def load_log_state(settings: Settings = SETTINGS) -> dict[str, Any]:
    path = settings.player_logs_state_file
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return state if isinstance(state, dict) else {}


def save_log_state(state: dict[str, Any], settings: Settings = SETTINGS) -> None:
    path = settings.player_logs_state_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def parse_summary(
    payload: dict[str, Any], game_id: str, day: date, season: Any
) -> list[dict[str, Any]]:
    """Extract real player points from one ESPN final-boxscore payload."""
    rows: list[dict[str, Any]] = []
    players = ((payload or {}).get("boxscore") or {}).get("players") or []
    for team_block in players:
        team = _text((team_block.get("team") or {}).get("displayName"))
        for group in team_block.get("statistics") or []:
            keys = [_text(key) for key in group.get("keys") or []]
            if "points" not in keys:
                continue
            point_index = keys.index("points")
            minute_index = keys.index("minutes") if "minutes" in keys else None
            for athlete in group.get("athletes") or []:
                stats = athlete.get("stats") or []
                if point_index >= len(stats):
                    continue
                info = athlete.get("athlete") or {}
                points = to_num(stats[point_index], 0.0)
                minutes = 0.0
                if minute_index is not None and minute_index < len(stats):
                    minutes = to_num(stats[minute_index], 0.0)
                did_not_play = 1 if athlete.get("didNotPlay") else 0
                if not stats:
                    did_not_play = 1
                rows.append({
                    "game_id": _text(game_id),
                    "date": day.isoformat(),
                    "season": _text(season),
                    "team": team,
                    "player_id": _text(info.get("id")),
                    "player_name": _text(info.get("displayName")),
                    "points": points,
                    "minutes": minutes,
                    "did_not_play": did_not_play,
                })
    return rows


def backfill_player_logs(
    start: date,
    end: date,
    history: pd.DataFrame,
    settings: Settings = SETTINGS,
    progress: Progress | None = None,
    max_games: int | None = None,
    fetcher: PlayerFetcher | None = None,
) -> dict[str, Any]:
    """Fetch real ESPN boxscores for finished games. Manual-only, resumable."""
    if end < start:
        raise ValueError("End date must be on or after start date")
    report = progress or (lambda _: None)
    if fetcher is None:
        from .espn import ESPNClient

        client = ESPNClient(settings)
        fetcher = client.summary

    settings.ensure_dirs()
    state = load_log_state(settings)
    existing = load_player_logs(settings)
    seen = set(existing["game_id"].astype(str))

    games: list[tuple[date, str, Any]] = []
    skipped = 0
    if not history.empty:
        for _, row in history.iterrows():
            day = _date_only(row.get("date"))
            game_id = _text(row.get("espn_id"))
            if day is None or not game_id or not (start <= day <= end):
                continue
            if game_id in seen or state.get(game_id, {}).get("done"):
                skipped += 1
                continue
            games.append((day, game_id, row.get("season", "")))
    games.sort(key=lambda item: (item[0], item[1]))
    run_games = games[:max_games] if max_games else games
    skipped += len(games) - len(run_games)

    added = 0
    failed = 0
    now = datetime.now(timezone.utc).isoformat()
    for number, (day, game_id, season) in enumerate(run_games, 1):
        report(f"Player logs {number}/{len(run_games)}: {day.isoformat()} {game_id}")
        try:
            payload = fetcher(game_id)
        except Exception as exc:
            log.warning("Summary unavailable for %s: %s", game_id, exc)
            payload = None
        rows = parse_summary(payload or {}, game_id, day, season) if payload else []
        if not rows:
            failed += 1
            continue
        incoming = pd.DataFrame(rows)
        existing = incoming if existing.empty else pd.concat([existing, incoming], ignore_index=True)
        added += len(rows)
        state[game_id] = {"done": True, "rows": len(rows), "date": day.isoformat(), "backfilled_at": now}
        save_log_state(state, settings)
        _atomic_csv(settings.player_logs_file, existing[PLAYER_LOG_COLUMNS])

    message = (
        f"Backfilled {added} real player-game row(s) from {len(run_games) - failed} game(s); "
        f"{failed} game(s) had no boxscore. {skipped} game(s) already done were skipped."
    )
    return {
        "games_run": len(run_games),
        "rows_added": added,
        "failed_games": failed,
        "skipped_games": skipped,
        "file": str(settings.player_logs_file),
        "message": message,
    }


def pregame_ppg(
    logs: pd.DataFrame,
    player_id: Any,
    player_name: Any,
    team_key: tuple[str, str] | None,
    target: date,
    window: int = PPG_WINDOW,
    min_games: int = MIN_PRIOR_GAMES,
) -> tuple[float, bool]:
    """Trailing PPG from strictly earlier games; (0, False) when unknown."""
    if logs.empty:
        return 0.0, False
    before = logs.copy()
    dates = pd.to_datetime(before["date"], errors="coerce").dt.date
    before = before[dates < target]
    if before.empty:
        return 0.0, False
    if team_key is not None:
        before = before[before["team"].map(_team_key) == team_key]
    if _text(player_id):
        before = before[before["player_id"].astype(str) == _text(player_id)]
    name = normalize_player_name(player_name)
    if name:
        before = before[before["player_name"].map(normalize_player_name) == name]
    before = before[to_num_frame(before["did_not_play"]) == 0]
    if len(before) < min_games:
        return 0.0, False
    sample = before.sort_values(["date", "game_id"]).tail(window)
    return round(float(sample["points"].mean()), 3), True


def to_num_frame(series: pd.Series) -> pd.Series:
    """Vectorized numeric conversion for a single column."""
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def live_injury_frame(games: Any) -> pd.DataFrame:
    """Build the same injury shape as the audited file from live ESPN injuries."""
    rows: list[dict[str, Any]] = []
    for game in games:
        for side in ("home", "away"):
            team = getattr(game, side, None)
            injuries = getattr(game, f"injuries_{side}", []) or []
            for injury in injuries:
                rows.append({
                    "game_id": _text(getattr(game, "game_id", "")),
                    "date": _date_only(getattr(game, "date", "")) or date.today(),
                    "team_side": side,
                    "team": _text(getattr(team, "name", "")),
                    "player": _text(getattr(injury, "player", "")),
                    "status": _text(getattr(injury, "status", "")),
                    "status_bucket": status_bucket(getattr(injury, "status", "")),
                })
    return pd.DataFrame(rows)


def attach_severity_columns(
    frame: pd.DataFrame,
    settings: Settings = SETTINGS,
    injuries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add real severity columns from injuries + strictly earlier player logs."""
    out = frame.copy()
    for column in SEVERITY_COLUMNS:
        out[column] = 0.0

    inj = load_injury_history(settings) if injuries is None else injuries
    logs = load_player_logs(settings)
    if inj is None or inj.empty or logs.empty:
        return out

    inj = inj.copy()
    inj["game_id"] = inj["game_id"].astype(str)
    inj["team_side"] = inj["team_side"].fillna("").astype(str).str.lower()
    inj["status_bucket"] = inj["status_bucket"].fillna("").astype(str).str.lower()
    inj["player"] = inj["player"].fillna("").map(normalize_player_name)

    logs = logs.copy()
    logs["player_id"] = logs["player_id"].astype(str)
    logs["player_name"] = logs["player_name"].map(normalize_player_name)
    logs["did_not_play"] = to_num_frame(logs["did_not_play"])

    for game_id, group in inj.groupby("game_id"):
        targets = out.index[out["espn_id"].astype(str) == game_id]
        if len(targets) == 0:
            continue
        target_date = _date_only(out.loc[targets[0], "date"])
        if target_date is None:
            continue
        for side in ("home", "away"):
            rows = group[group["team_side"] == side]
            if rows.empty:
                continue
            team_key = _team_key(out.loc[targets[0], f"{side}_team"])
            missing = weighted = star = 0.0
            known = 0
            eligible = 0
            for _, injury in rows.iterrows():
                bucket = injury["status_bucket"]
                name = injury["player"]
                if bucket not in STATUS_WEIGHTS or not name:
                    continue
                eligible += 1
                ppg, found = pregame_ppg(logs, "", name, team_key, target_date)
                if not found:
                    last = name.split()[-1:]
                    candidates = sorted(logs["player_name"].unique())
                    candidates = [c for c in candidates if c.split()[-1:] == last]
                    if len(candidates) == 1:
                        ppg, found = pregame_ppg(logs, "", candidates[0], team_key, target_date)
                if not found:
                    continue
                weight = STATUS_WEIGHTS[bucket]
                missing += ppg
                weighted += ppg * weight
                known += 1
                if bucket == "out" and ppg >= STAR_PPG:
                    star = 1.0
            denominator = max(eligible, 1)
            out.loc[targets, f"{side}_missing_ppg"] = round(missing, 3)
            out.loc[targets, f"{side}_missing_ppg_weighted"] = round(weighted, 3)
            out.loc[targets, f"{side}_star_out"] = star
            out.loc[targets, f"{side}_ppg_known"] = round(known / denominator, 3)
    return out
