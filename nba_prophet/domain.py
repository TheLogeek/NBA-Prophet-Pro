"""Typed domain objects. DataFrames are only produced at the storage boundary."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from math import isfinite
from typing import Any

from .teams import Team
from .utils import to_int, to_num

HISTORICAL_COLUMNS = [
    "date", "home_team", "away_team", "home_score", "away_score", "total_score", "season",
    "espn_id", "home_fg_pct", "away_fg_pct", "home_3p_pct", "away_3p_pct", "home_ft_pct",
    "away_ft_pct", "home_reb", "away_reb", "home_ast", "away_ast", "home_fga", "away_fga",
    "home_fta", "away_fta", "home_3pa", "away_3pa", "home_q1", "home_q2", "home_q3",
    "home_q4", "away_q1", "away_q2", "away_q3", "away_q4", "home_ht_score", "away_ht_score",
    "attendance", "neutral_site", "national_tv",
]


@dataclass(frozen=True)
class Injury:
    team_id: str
    player: str
    status: str
    position: str = ""
    detail: str = ""
    description: str = ""
    is_key: bool = False

    @property
    def label(self) -> str:
        bits = [self.player]
        if self.position:
            bits.append(f"{self.position}")
        if self.detail:
            bits.append(self.detail)
        bits.append(self.status)
        return " ".join(bits)


@dataclass
class Game:
    game_id: str
    date: date
    home: Team
    away: Team
    status: str = "scheduled"  # scheduled | live | final
    season_type: int = 2  # ESPN: 1 preseason, 2 regular, 3 postseason
    start_utc: datetime | None = None
    home_score: float | None = None
    away_score: float | None = None
    quarters_home: tuple[float, ...] = ()
    quarters_away: tuple[float, ...] = ()
    stats_home: dict[str, float] = field(default_factory=dict)
    stats_away: dict[str, float] = field(default_factory=dict)
    attendance: float | None = None
    neutral_site: bool = False
    national_tv: bool = False
    over_line: float | None = None
    over_price: float | None = None
    under_price: float | None = None
    injuries_home: list[Injury] = field(default_factory=list)
    injuries_away: list[Injury] = field(default_factory=list)

    @property
    def is_final(self) -> bool:
        return self.status == "final"

    @property
    def season(self) -> int:
        # NBA season is labelled by its starting year: Oct 2025 -> 2025.
        return self.date.year if self.date.month >= 8 else self.date.year - 1

    def historical_row(self) -> dict[str, Any]:
        """Map to the historical CSV schema. Scores are preserved, never clipped."""
        quarters = {f"home_q{i + 1}": to_num(self.quarters_home[i]) if i < len(self.quarters_home) else 0.0 for i in range(4)}
        quarters.update({f"away_q{i + 1}": to_num(self.quarters_away[i]) if i < len(self.quarters_away) else 0.0 for i in range(4)})
        stats = _flatten_stats(self.stats_home, self.stats_away)
        home_score = to_num(self.home_score, 0.0)
        away_score = to_num(self.away_score, 0.0)
        row = {
            "date": self.date.isoformat(),
            "home_team": self.home.name,
            "away_team": self.away.name,
            "home_score": home_score,
            "away_score": away_score,
            "total_score": home_score + away_score,
            "season": self.season,
            "espn_id": self.game_id,
            "attendance": to_num(self.attendance, 0.0),
            "neutral_site": int(self.neutral_site),
            "national_tv": int(self.national_tv),
            **stats,
            **quarters,
        }
        row["home_ht_score"] = to_num(row.get("home_q1"), 0) + to_num(row.get("home_q2"), 0)
        row["away_ht_score"] = to_num(row.get("away_q1"), 0) + to_num(row.get("away_q2"), 0)
        return {column: row.get(column) for column in HISTORICAL_COLUMNS}

    def market_row(self) -> dict[str, Any]:
        return {
            "over_line": to_num(self.over_line),
            "over_price": to_num(self.over_price, -110.0),
            "under_price": to_num(self.under_price, -110.0),
        }

    def injury_row(self) -> dict[str, Any]:
        # Count by the same buckets used to build the training labels. The live
        # feed emits "Day-To-Day" (and occasionally "Suspension"), which must map
        # to questionable/out instead of being silently counted as zero.
        from .player_logs import status_bucket

        def summary(injuries: list[Injury]) -> dict[str, Any]:
            counts = {label: 0 for label in ("out", "doubtful", "questionable")}
            for injury in injuries:
                bucket = status_bucket(injury.status)
                if bucket in counts:
                    counts[bucket] += 1
            notes = "; ".join(i.label for i in injuries[:6])
            return {
                "inj_out": counts["out"],
                "inj_doubtful": counts["doubtful"],
                "inj_questionable": counts["questionable"],
                "inj_key_out": sum(
                    1 for i in injuries if i.is_key and status_bucket(i.status) == "out"
                ),
                "inj_notes": notes,
            }

        home = summary(self.injuries_home)
        away = summary(self.injuries_away)
        return {
            f"home_{k}" if k != "inj_notes" else "home_inj_notes": v for k, v in home.items()
        } | {
            f"away_{k}" if k != "inj_notes" else "away_inj_notes": v for k, v in away.items()
        }


def _flatten_stats(home: dict[str, float], away: dict[str, float]) -> dict[str, float]:
    mapping = {
        "fieldGoalPct": "fg_pct",
        "threePointFieldGoalPct": "3p_pct",
        "freeThrowPct": "ft_pct",
        "totalRebounds": "reb",
        "assists": "ast",
        "fieldGoalsAttempted": "fga",
        "freeThrowsAttempted": "fta",
        "threePointFieldGoalsAttempted": "3pa",
    }

    def split(stats: dict[str, float]) -> dict[str, float]:
        result: dict[str, float] = {}
        for source, target in mapping.items():
            value = stats.get(source)
            if value is not None:
                result[target] = to_num(value)
        for composite, targets in (
            ("fieldGoalsMade-fieldGoalsAttempted", ("fgm", "fga")),
            ("freeThrowsMade-freeThrowsAttempted", ("ftm", "fta")),
            ("threePointFieldGoalsMade-threePointFieldGoalsAttempted", ("3pm", "3pa")),
        ):
            raw = str(stats.get(composite, ""))
            if "-" in raw:
                made, attempted = raw.split("-", 1)
                result[targets[0]] = to_num(made)
                result[targets[1]] = to_num(attempted)
        return result

    hs, as_ = split(home), split(away)
    return {f"home_{key}": value for key, value in hs.items()} | {f"away_{key}": value for key, value in as_.items()}


@dataclass
class Prediction:
    game_id: str
    date: date
    home_team: str
    away_team: str
    pred_home_score: float
    pred_away_score: float
    pred_total: float
    pred_total_direct: float
    pred_total_sum: float
    pred_ht_home: float
    pred_ht_away: float
    pred_ht_total: float
    home_win_prob: float
    agreement: float
    typical_error: float = 0.0
    over_line: float | None = None
    over_price: float | None = None
    under_price: float | None = None
    start_utc: datetime | None = None
    game_time: str = ""
    home_inj_out: int = 0
    home_inj_doubtful: int = 0
    home_inj_questionable: int = 0
    home_inj_key_out: int = 0
    home_inj_notes: str = ""
    away_inj_out: int = 0
    away_inj_doubtful: int = 0
    away_inj_questionable: int = 0
    away_inj_key_out: int = 0
    away_inj_notes: str = ""
    injury_adj_home: float = 0.0
    injury_adj_away: float = 0.0
    injury_notes: str = ""
    model_version: str = ""
    prediction_timestamp: datetime | None = None
    actual_home: float | None = None
    actual_away: float | None = None
    actual_ht_home: float | None = None
    actual_ht_away: float | None = None

    @property
    def over_under(self) -> str | None:
        """No line -> no pick. Never default to UNDER on NaN."""
        if self.over_line is None:
            return None
        return "OVER" if self.pred_total > self.over_line else "UNDER"

    @property
    def pred_winner(self) -> str:
        return self.home_team if self.home_win_prob >= 0.5 else self.away_team

    @property
    def line_edge(self) -> float | None:
        """Points between our projected total and a real market line, if any."""
        if self.over_line is None or not isfinite(self.over_line):
            return None
        return self.pred_total - self.over_line

    @property
    def favorite(self) -> str:
        return self.home_team if self.home_win_prob >= 0.5 else self.away_team

    @property
    def underdog(self) -> str:
        return self.away_team if self.home_win_prob >= 0.5 else self.home_team

    @property
    def favorite_probability(self) -> float:
        return max(self.home_win_prob, 1.0 - self.home_win_prob)

    @property
    def pick_strength(self) -> str:
        """Plain-English strength of the projected winner, for non-technical users."""
        p = self.favorite_probability
        if p >= 0.75:
            return "Strong lean"
        if p >= 0.63:
            return "Clear lean"
        if p >= 0.55:
            return "Slight lean"
        return "Toss-up"

    @property
    def winner_confidence(self) -> float:
        return self.favorite_probability * 100.0

    def to_row(self) -> dict[str, Any]:
        data = asdict(self)
        data["date"] = self.date.isoformat()
        data["prediction_timestamp"] = self.prediction_timestamp.isoformat() if self.prediction_timestamp else ""
        data["start_utc"] = self.start_utc.isoformat() if self.start_utc else ""
        data["over_under"] = self.over_under or ""
        data["line"] = self.over_line
        data["pred_winner"] = self.pred_winner
        data["winner_confidence"] = self.winner_confidence
        data.pop("pred_total_direct", None)  # kept below with explicit alias
        data.pop("pred_total_sum", None)
        data["pred_total_direct"] = self.pred_total_direct
        data["pred_total_sum"] = self.pred_total_sum
        return data
