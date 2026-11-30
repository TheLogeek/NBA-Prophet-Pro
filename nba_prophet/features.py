"""Leakage-free feature construction shared by training and prediction.

The rule enforced here: a feature for game G may only use games that ended
strictly before G's date. Same-day games are excluded, so an early tip never
sees a late tip's result. Outcome columns on *target* rows are ignored.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

import numpy as np
import pandas as pd

from .config import Settings, SETTINGS
from .logging_setup import get_logger
from .player_logs import SEVERITY_COLUMNS
from .teams import resolve_team
from .utils import to_num

log = get_logger("features")

WINDOWS = (5, 10, 20)
BASE_STATS = (
    "points_for", "points_against", "margin", "pace", "fg_pct", "3p_pct", "ft_pct",
    "reb", "ast", "fga", "fta", "3pa", "to", "ht_for", "ht_against",
)
INJURY_WEIGHTS = {"out": 1.0, "doubtful": 0.5, "questionable": 0.25, "probable": 0.1}


@dataclass
class TeamState:
    games: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=max(WINDOWS)))
    all_games: list[dict[str, Any]] = field(default_factory=list)
    elo: float = 1500.0
    last_date: pd.Timestamp | None = None
    season_games: int = 0
    season: int | None = None

    @property
    def played(self) -> int:
        return len(self.all_games)

    @staticmethod
    def record(game: dict[str, Any]) -> dict[str, Any]:
        for_ = to_num(game.get("points_for"), 0.0)
        against = to_num(game.get("points_against"), 0.0)
        return {
            "date": game["date"],
            "season": game.get("season", 0),
            "opponent": game.get("opponent", ""),
            "points_for": for_,
            "points_against": against,
            "margin": for_ - against,
            "pace": to_num(game.get("pace"), 0.0),
            "fg_pct": to_num(game.get("fg_pct"), 0.0),
            "3p_pct": to_num(game.get("3p_pct"), 0.0),
            "ft_pct": to_num(game.get("ft_pct"), 0.0),
            "reb": to_num(game.get("reb"), 0.0),
            "ast": to_num(game.get("ast"), 0.0),
            "fga": to_num(game.get("fga"), 0.0),
            "fta": to_num(game.get("fta"), 0.0),
            "3pa": to_num(game.get("3pa"), 0.0),
            "to": to_num(game.get("to"), 0.0),
            "ht_for": to_num(game.get("ht_for"), 0.0),
            "ht_against": to_num(game.get("ht_against"), 0.0),
        }

    def update(self, game: dict[str, Any], k: float = 20.0) -> None:
        entry = self.record(game)
        # Reset per-season counters and regress ratings toward the mean between seasons.
        if self.season is not None and entry["season"] != self.season:
            self.elo = 1500.0 + 0.7 * (self.elo - 1500.0)
            self.season_games = 0
        self.season = entry["season"]
        self.games.append(entry)
        self.all_games.append(entry)
        self.last_date = entry["date"]
        self.season_games += 1
        opponent_elo = float(game.get("opponent_elo", 1500.0))
        home_bonus = 65.0 if game.get("home") else 0.0
        expected = 1.0 / (1.0 + 10 ** (-(self.elo + home_bonus - opponent_elo) / 400.0))
        actual = 1.0 if entry["margin"] > 0 else 0.0
        self.elo += k * (actual - expected)


def _team_identity(value: Any) -> tuple[str, str]:
    team = resolve_team(str(value)) if value is not None else None
    return (team.name, team.id) if team else (str(value), str(value))


class FeatureEngineer:
    """Stateful builder; call :meth:`build` once for a whole batch, not per game."""

    def __init__(self, settings: Settings = SETTINGS) -> None:
        self.settings = settings

    def build(
        self,
        history: pd.DataFrame,
        targets: pd.DataFrame | None = None,
        *,
        interleave: bool | None = None,
    ) -> pd.DataFrame:
        """Return one feature row per target game (defaults to history itself).

        ``interleave=True`` means targets are historical rows: build each row's
        features *before* advancing state with that row's result. This is what
        prevents future information from leaking into training features.
        """
        if history.empty:
            return pd.DataFrame(index=(targets.index if targets is not None else history.index))
        target_index = (history if targets is None else targets).index
        if interleave is None:
            interleave = targets is None or (
                "espn_id" in targets.columns and set(targets["espn_id"].astype(str)) <= set(history["espn_id"].astype(str))
            )
        targets = history if targets is None else targets
        history = self._prepare(history, require_outcomes=True)
        targets = self._prepare(targets, require_outcomes=False)

        states: dict[str, TeamState] = defaultdict(TeamState)
        h2h: dict[tuple[str, str], deque[tuple[str, float]]] = defaultdict(lambda: deque(maxlen=5))
        features: list[dict[str, float]] = []

        if interleave:
            # All games on a date see the SAME pre-date state. This prevents a
            # late tip from leaking into an early tip's training features.
            for _, daily_rows in groupby(history, key=lambda row: row["date_ts"]):
                batch = list(daily_rows)
                for row in batch:
                    block = self._features_for(states, h2h, row)
                    block["_pos"] = row["_pos"]
                    features.append(block)
                for row in batch:
                    self._advance(states, h2h, row)
        else:
            for row in history:
                self._advance(states, h2h, row)
            for row in targets:
                block = self._features_for(states, h2h, row)
                block["_pos"] = row["_pos"]
                features.append(block)

        result = pd.DataFrame(features).set_index("_pos").sort_index()
        result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        result.index = target_index
        log.debug("Built %d features for %d games (interleave=%s)", result.shape[1], len(result), interleave)
        return result

    # --------------------------------------------------------------- internal steps

    def _prepare(self, frame: pd.DataFrame, require_outcomes: bool) -> list[dict[str, Any]]:
        df = frame.copy()
        df["_pos"] = np.arange(len(df))
        df["date_ts"] = pd.to_datetime(df["date"], errors="coerce")
        if df["date_ts"].isna().any():
            raise ValueError("feature input contains invalid dates")
        home_ids = df["home_team"].map(_team_identity)
        away_ids = df["away_team"].map(_team_identity)
        df["home_key"] = [item[1] for item in home_ids]
        df["away_key"] = [item[1] for item in away_ids]
        season_values = df["season"] if "season" in df.columns else np.nan
        inferred = df["date_ts"].dt.year.where(df["date_ts"].dt.month >= 8, df["date_ts"].dt.year - 1)
        df["season_value"] = pd.to_numeric(season_values, errors="coerce").fillna(inferred).astype(int)
        if require_outcomes:
            for column in ("home_score", "away_score"):
                if column not in df.columns:
                    raise ValueError(f"historical input missing {column}")
        sort_columns = ["date_ts"] + (["espn_id"] if "espn_id" in df.columns else [])
        return df.sort_values(sort_columns).to_dict("records")

    @staticmethod
    def _game_record(row: dict[str, Any], home: bool) -> dict[str, Any]:
        prefix = "home" if home else "away"
        opp_prefix = "away" if home else "home"
        return {
            "date": row["date_ts"],
            "season": row["season_value"],
            "home": home,
            "opponent": row["away_key" if home else "home_key"],
            "points_for": to_num(row.get(f"{prefix}_score")),
            "points_against": to_num(row.get(f"{opp_prefix}_score")),
            "margin": to_num(row.get(f"{prefix}_score")) - to_num(row.get(f"{opp_prefix}_score")),
            "pace": (
                to_num(row.get(f"{prefix}_fga"), 0.0)
                + 0.44 * to_num(row.get(f"{prefix}_fta"), 0.0)
                + to_num(row.get(f"{prefix}_to"), 0.0)
            ),
            "fg_pct": to_num(row.get(f"{prefix}_fg_pct")),
            "3p_pct": to_num(row.get(f"{prefix}_3p_pct")),
            "ft_pct": to_num(row.get(f"{prefix}_ft_pct")),
            "reb": to_num(row.get(f"{prefix}_reb")),
            "ast": to_num(row.get(f"{prefix}_ast")),
            "fga": to_num(row.get(f"{prefix}_fga")),
            "fta": to_num(row.get(f"{prefix}_fta")),
            "3pa": to_num(row.get(f"{prefix}_3pa")),
            "to": to_num(row.get(f"{prefix}_to")),
            "ht_for": to_num(row.get(f"{prefix}_ht_score")),
            "ht_against": to_num(row.get(f"{opp_prefix}_ht_score")),
        }

    @classmethod
    def _advance(cls, states: dict[str, TeamState], h2h: dict[tuple[str, str], deque[tuple[str, float]]], row: dict[str, Any]) -> None:
        home_key, away_key = row["home_key"], row["away_key"]
        home_rec = cls._game_record(row, home=True)
        away_rec = cls._game_record(row, home=False)
        home_rec["opponent_elo"] = states[home_key].elo
        away_rec["opponent_elo"] = states[away_key].elo
        states[home_key].update(home_rec)
        states[away_key].update(away_rec)
        h2h[tuple(sorted((home_key, away_key)))].append((home_key, home_rec["margin"]))

    @staticmethod
    def _team_features(
        state: TeamState,
        as_home: bool,
        date: pd.Timestamp,
        season: int,
        opponent_elo: float,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        recent = list(state.games)
        for window in WINDOWS:
            sample = recent[-window:]
            for stat in BASE_STATS:
                values = [entry[stat] for entry in sample]
                out[f"roll{window}_{stat}"] = float(np.mean(values)) if values else 0.0
        out["games_played"] = float(state.played)
        out["season_games"] = float(state.season_games)
        out["rest_days"] = float(min((date - state.last_date).days, 14)) if state.last_date else 7.0
        out["elo"] = state.elo
        out["elo_vs_opponent"] = state.elo - opponent_elo
        out["is_home"] = 1.0 if as_home else 0.0
        season_games = [g for g in state.all_games if g["season"] == season]
        out["season_win_pct"] = float(np.mean([g["margin"] > 0 for g in season_games])) if season_games else 0.5
        out["season_margin"] = float(np.mean([g["margin"] for g in season_games])) if season_games else 0.0
        return out

    @classmethod
    def _features_for(
        cls,
        states: dict[str, TeamState],
        h2h: dict[tuple[str, str], deque[tuple[str, float]]],
        row: dict[str, Any],
    ) -> dict[str, float]:
        home_state, away_state = states[row["home_key"]], states[row["away_key"]]
        home = cls._team_features(home_state, True, row["date_ts"], row["season_value"], away_state.elo)
        away = cls._team_features(away_state, False, row["date_ts"], row["season_value"], home_state.elo)

        out: dict[str, float] = {}
        for prefix, block in (("home", home), ("away", away)):
            out.update({f"{prefix}_{key}": value for key, value in block.items()})
        diff_keys = [k for k in home if k.startswith("roll") or k in {
            "elo", "rest_days", "season_margin", "season_win_pct", "games_played",
        }]
        for key in diff_keys:
            out[f"diff_{key}"] = home[key] - away[key]

        pair = h2h.get(tuple(sorted((row["home_key"], row["away_key"]))), deque())
        margins = [margin if past_home == row["home_key"] else -margin for past_home, margin in pair]
        out["h2h_games"] = float(len(pair))
        out["h2h_home_margin"] = float(np.mean(margins)) if margins else 0.0
        out["pace_matchup"] = (home["roll10_pace"] + away["roll10_pace"]) / 2.0
        out["rest_advantage"] = home["rest_days"] - away["rest_days"]

        home_inj = {name: to_num(row.get(f"home_inj_{name}", 0)) for name in INJURY_WEIGHTS}
        away_inj = {name: to_num(row.get(f"away_inj_{name}", 0)) for name in INJURY_WEIGHTS}
        home_pressure = sum(home_inj[name] * weight for name, weight in INJURY_WEIGHTS.items())
        away_pressure = sum(away_inj[name] * weight for name, weight in INJURY_WEIGHTS.items())
        home_available = to_num(row.get("home_inj_report_available", 0))
        away_available = to_num(row.get("away_inj_report_available", 0))
        for side, values in (("home", home_inj), ("away", away_inj)):
            for name in INJURY_WEIGHTS:
                out[f"{side}_inj_{name}"] = values[name]
            out[f"{side}_inj_listed"] = to_num(row.get(f"{side}_inj_listed", 0))
            out[f"{side}_inj_report_available"] = to_num(
                row.get(f"{side}_inj_report_available", 0)
            )
        out["injury_advantage"] = away_pressure - home_pressure
        out["injury_pressure"] = home_pressure + away_pressure
        out["injury_count_advantage"] = away_inj["out"] - home_inj["out"]
        out["injury_report_available"] = min(home_available, away_available)
        for column in SEVERITY_COLUMNS:
            out[column] = to_num(row.get(column, 0.0))

        out["season_progress"] = float((row["date_ts"] - pd.Timestamp(year=row["season_value"], month=10, day=1)).days)
        out["month"] = float(row["date_ts"].month)
        return out
