"""Manual, audited player boxscores and real injury-severity features.

No launch-time network. Every PPG is computed only from games that ended
strictly before the target game, so no target-night boxscore can leak into a
prediction or a training row.
"""

from __future__ import annotations

import json
import os
import re
from bisect import bisect_left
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
IMPACT_COLUMNS = (
    "home_missing_minutes", "away_missing_minutes",
    "home_missing_minutes_weighted", "away_missing_minutes_weighted",
    "home_missing_minutes_share", "away_missing_minutes_share",
    "home_missing_points_share", "away_missing_points_share",
    "home_star_out_minutes", "away_star_out_minutes",
    "home_minutes_known", "away_minutes_known",
)
SEVERITY_COLUMNS = (
    "home_missing_ppg", "away_missing_ppg",
    "home_missing_ppg_weighted", "away_missing_ppg_weighted",
    "home_star_out", "away_star_out",
    "home_ppg_known", "away_ppg_known",
) + IMPACT_COLUMNS
STATUS_WEIGHTS = {"out": 1.0, "doubtful": 0.5, "questionable": 0.25, "probable": 0.1}
PPG_WINDOW = 10
MIN_PRIOR_GAMES = 3
STAR_PPG = 20.0
STAR_MINUTES = 28.0
TEAM_REGULATION_MINUTES = 240.0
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
    """Map any feed's status text onto the four buckets the model was trained on.

    Training labels come from the NBA PDFs (Out/Questionable/Probable/Doubtful),
    but the live ESPN feed also emits ``Day-To-Day`` and ``Suspension``. Those are
    real availability states, so they must reach the model instead of being
    silently dropped. Map them to the closest trained bucket rather than inventing
    a new one the model has never seen:

    * ``Day-To-Day`` -> ``questionable`` (genuinely a game-time decision)
    * ``Suspension`` -> ``out`` (definitely not playing)
    """
    low = _text(status).lower()
    for bucket in STATUS_WEIGHTS:
        if low.startswith(bucket):
            return bucket
    if low.startswith(("day-to-day", "day to day", "gtd", "game time", "game-time")):
        return "questionable"
    if low.startswith("suspension") or low.startswith("suspend"):
        return "out"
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


class _SeverityIndex:
    """One pass over the player log makes every pre-game stat a binary search.

    The old lookup copied and re-normalized the whole 147k-row log for each of
    ~58k injury rows. Here names/teams/dates are normalized once, DNPs are
    dropped once, and each player's games are stored as a sorted date list with
    prefix sums of points and minutes. A query is O(log n) and reads the trailing
    window in constant time. Team scoring totals are indexed the same way so a
    player's points can be expressed as a share of their team's output.
    """

    def __init__(self, logs: pd.DataFrame) -> None:
        # (name, team_key) -> (dates, points_prefix, minutes_prefix)
        self._series: dict[
            tuple[str, tuple[str, str]], tuple[list[date], list[float], list[float]]
        ] = {}
        self._team_series: dict[tuple[str, str], tuple[list[date], list[float]]] = {}
        self._names_by_last: dict[str, list[str]] = {}
        if logs is None or logs.empty:
            return

        points = to_num_frame(logs["points"])
        minutes = to_num_frame(logs["minutes"])
        did_not_play = to_num_frame(logs["did_not_play"])
        dates = pd.to_datetime(logs["date"], errors="coerce").dt.date
        usable = dates.notna() & (did_not_play == 0)
        if not bool(usable.any()):
            return

        subset = pd.DataFrame({
            "date": dates[usable],
            "game_id": logs.loc[usable, "game_id"].astype(str),
            "name": logs.loc[usable, "player_name"].map(normalize_player_name),
            "team_key": logs.loc[usable, "team"].map(_team_key),
            "points": points[usable],
            "minutes": minutes[usable],
        }).sort_values(["date", "game_id"], kind="mergesort")

        for day, name, team_key, value, mins in zip(
            subset["date"], subset["name"], subset["team_key"],
            subset["points"], subset["minutes"],
        ):
            if not name:
                continue
            key = (name, team_key)
            series = self._series.get(key)
            if series is None:
                series = ([], [0.0], [0.0])
                self._series[key] = series
            series[0].append(day)
            series[1].append(series[1][-1] + float(value))
            series[2].append(series[2][-1] + float(mins))

        for name in sorted({name for name, _ in self._series}):
            words = name.split()
            if words:
                self._names_by_last.setdefault(words[-1], []).append(name)

        team_totals = (
            subset.groupby(["game_id", "team_key"], as_index=False)
            .agg(date=("date", "first"), points=("points", "sum"))
            .sort_values(["date", "game_id"], kind="mergesort")
        )
        for day, team_key, value in zip(
            team_totals["date"], team_totals["team_key"], team_totals["points"]
        ):
            entry = self._team_series.get(team_key)
            if entry is None:
                entry = ([], [])
                self._team_series[team_key] = entry
            entry[0].append(day)
            entry[1].append(float(value))

    @property
    def ready(self) -> bool:
        return bool(self._series)

    def pregame_profile(
        self,
        name: str,
        team_key: tuple[str, str],
        target: date,
        window: int = PPG_WINDOW,
        min_games: int = MIN_PRIOR_GAMES,
    ) -> tuple[float, float, bool]:
        """Trailing (points, minutes) per game from strictly earlier games."""
        series = self._series.get((name, team_key))
        if series is None:
            return 0.0, 0.0, False
        dates, points_prefix, minutes_prefix = series
        count = bisect_left(dates, target)
        if count < min_games:
            return 0.0, 0.0, False
        start = max(0, count - window)
        games = count - start
        points = (points_prefix[count] - points_prefix[start]) / games
        minutes = (minutes_prefix[count] - minutes_prefix[start]) / games
        return round(points, 3), round(minutes, 3), True

    def pregame_ppg(
        self,
        name: str,
        team_key: tuple[str, str],
        target: date,
        window: int = PPG_WINDOW,
        min_games: int = MIN_PRIOR_GAMES,
    ) -> tuple[float, bool]:
        points, _, found = self.pregame_profile(name, team_key, target, window, min_games)
        return points, found

    def team_pregame_points(
        self,
        team_key: tuple[str, str],
        target: date,
        window: int = PPG_WINDOW,
    ) -> tuple[float, bool]:
        """Trailing team points per game from strictly earlier team games."""
        entry = self._team_series.get(team_key)
        if entry is None:
            return 0.0, False
        dates, values = entry
        count = bisect_left(dates, target)
        if count < 1:
            return 0.0, False
        start = max(0, count - window)
        sample = values[start:count]
        return round(float(sum(sample) / len(sample)), 3), True

    def unique_name_for_last(self, name: str) -> str | None:
        """Match the old fallback: only a unique surname is safe to reuse."""
        words = name.split()
        if not words:
            return None
        candidates = self._names_by_last.get(words[-1], [])
        return candidates[0] if len(candidates) == 1 else None



def attach_severity_columns(
    frame: pd.DataFrame,
    settings: Settings = SETTINGS,
    injuries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add real severity columns from injuries + strictly earlier player logs."""
    out = frame.copy()
    values = {column: [0.0] * len(out) for column in SEVERITY_COLUMNS}

    inj = load_injury_history(settings) if injuries is None else injuries
    if inj is None or inj.empty:
        for column in SEVERITY_COLUMNS:
            out[column] = values[column]
        return out

    inj = inj.copy()
    inj["game_id"] = inj["game_id"].astype(str)
    inj["team_side"] = inj["team_side"].fillna("").astype(str).str.lower()
    inj["status_bucket"] = inj["status_bucket"].fillna("").astype(str).str.lower()
    inj["player"] = inj["player"].fillna("").map(normalize_player_name)

    index = _SeverityIndex(load_player_logs(settings))
    if not index.ready:
        for column in SEVERITY_COLUMNS:
            out[column] = values[column]
        return out

    positions_by_game: dict[str, list[int]] = {}
    for position, game_id in enumerate(out["espn_id"].astype(str)):
        positions_by_game.setdefault(game_id, []).append(position)

    for game_id, group in inj.groupby("game_id", sort=False):
        positions = positions_by_game.get(game_id)
        if not positions:
            continue
        anchor = out.iloc[positions[0]]
        target_date = _date_only(anchor["date"])
        if target_date is None:
            continue
        for side in ("home", "away"):
            rows = group[group["team_side"] == side]
            if rows.empty:
                continue
            team_key = _team_key(anchor[f"{side}_team"])
            missing = weighted = star = 0.0
            missing_minutes = weighted_minutes = 0.0
            minutes_share = points_share = 0.0
            star_minutes = 0.0
            known = eligible = minutes_known = 0
            team_points, team_known = index.team_pregame_points(team_key, target_date)
            for _, injury in rows.iterrows():
                bucket = injury["status_bucket"]
                name = injury["player"]
                if bucket not in STATUS_WEIGHTS or not name:
                    continue
                eligible += 1
                resolved = name
                ppg, mpg, found = index.pregame_profile(resolved, team_key, target_date)
                if not found:
                    candidate = index.unique_name_for_last(resolved)
                    if candidate is not None:
                        resolved = candidate
                        ppg, mpg, found = index.pregame_profile(resolved, team_key, target_date)
                if not found:
                    continue
                weight = STATUS_WEIGHTS[bucket]
                missing += ppg
                weighted += ppg * weight
                missing_minutes += mpg
                weighted_minutes += mpg * weight
                minutes_share += (mpg / TEAM_REGULATION_MINUTES) * weight
                if team_known and team_points > 0:
                    points_share += (ppg / team_points) * weight
                known += 1
                if mpg > 0:
                    minutes_known += 1
                if bucket == "out":
                    if ppg >= STAR_PPG:
                        star = 1.0
                    if mpg >= STAR_MINUTES:
                        star_minutes = 1.0
            denominator = max(eligible, 1)
            for position in positions:
                values[f"{side}_missing_ppg"][position] = round(missing, 3)
                values[f"{side}_missing_ppg_weighted"][position] = round(weighted, 3)
                values[f"{side}_star_out"][position] = star
                values[f"{side}_ppg_known"][position] = round(known / denominator, 3)
                values[f"{side}_missing_minutes"][position] = round(missing_minutes, 3)
                values[f"{side}_missing_minutes_weighted"][position] = round(weighted_minutes, 3)
                values[f"{side}_missing_minutes_share"][position] = round(minutes_share, 4)
                values[f"{side}_missing_points_share"][position] = round(points_share, 4)
                values[f"{side}_star_out_minutes"][position] = star_minutes
                values[f"{side}_minutes_known"][position] = round(minutes_known / denominator, 3)

    for column in SEVERITY_COLUMNS:
        out[column] = values[column]
    return out
