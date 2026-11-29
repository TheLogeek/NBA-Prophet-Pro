"""Cache/dataset storage boundary: validation, atomic writes, honest freshness."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import Settings, SETTINGS
from .domain import HISTORICAL_COLUMNS, Game
from .logging_setup import get_logger
from .utils import atomic_write_csv, atomic_write_json, file_hash, is_finite, parse_date, to_num

log = get_logger("data")

BET_COLUMNS = [
    "slip_id", "placed_at", "stake", "leg_no", "game_id", "date",
    "home_team", "away_team", "bet_type", "selection", "line", "odds",
    "pred_winner", "pred_total", "model_version", "note",
]

PREDICTION_COLUMNS = [
    "game_id", "date", "home_team", "away_team", "start_utc", "game_time",
    "over_line", "over_price", "under_price", "line", "over_under",
    "pred_home_score", "pred_away_score", "pred_total", "pred_total_direct", "pred_total_sum",
    "agreement", "typical_error", "pred_ht_home", "pred_ht_away", "pred_ht_total",
    "home_win_prob", "pred_winner", "winner_confidence",
    "home_inj_out", "home_inj_doubtful", "home_inj_questionable", "home_inj_key_out", "home_inj_notes",
    "away_inj_out", "away_inj_doubtful", "away_inj_questionable", "away_inj_key_out", "away_inj_notes",
    "injury_adj_home", "injury_adj_away", "injury_notes",
    "model_version", "prediction_timestamp",
    "actual_home", "actual_away", "actual_ht_home", "actual_ht_away",
]


class CacheRepository:
    def __init__(self, settings: Settings = SETTINGS) -> None:
        self.settings = settings
        settings.ensure_dirs()

    # ------------------------------------------------------------------ historical

    def load_historical(self) -> pd.DataFrame:
        path = self.settings.historical_file
        if not path.exists():
            return pd.DataFrame(columns=HISTORICAL_COLUMNS)
        frame = pd.read_csv(path)
        return self.validate_historical(frame)

    def validate_historical(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Coerce types and DROP invalid rows. Never silently rewrite a real score."""
        if frame.empty:
            return pd.DataFrame(columns=HISTORICAL_COLUMNS)
        df = frame.copy()
        for column in HISTORICAL_COLUMNS:
            if column not in df.columns:
                df[column] = pd.NA

        df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.date
        numeric = [c for c in HISTORICAL_COLUMNS if c not in {"date", "home_team", "away_team", "espn_id"}]
        for column in numeric:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        valid_scores = (
            df["home_score"].between(self.settings.score_min, self.settings.score_max)
            & df["away_score"].between(self.settings.score_min, self.settings.score_max)
        )
        valid_halves = (
            (df["home_ht_score"].isna() | (df["home_ht_score"] <= df["home_score"]))
            & (df["away_ht_score"].isna() | (df["away_ht_score"] <= df["away_score"]))
        )
        bad = (~valid_scores) | (~valid_halves) | df["date"].isna() | df["home_team"].isna() | df["away_team"].isna()
        if bad.any():
            log.warning("Dropping %d invalid historical rows (never clipping real scores)", int(bad.sum()))
            df = df[~bad].copy()

        df["season"] = pd.to_numeric(df["season"], errors="coerce").fillna(
            pd.to_datetime(df["date"]).dt.year.where(pd.to_datetime(df["date"]).dt.month >= 8,
                                                     pd.to_datetime(df["date"]).dt.year - 1)
        ).astype(int)
        # Older caches clipped team scores to 70-150 but left the true total in
        # this column. Preserve it instead of recomputing from clipped scores.
        raw_total = pd.to_numeric(df["total_score"], errors="coerce")
        score_sum = df["home_score"] + df["away_score"]
        trustworthy_total = raw_total.between(100, 400) & ((raw_total - score_sum).abs() <= 80)
        df["total_score"] = raw_total.where(trustworthy_total, score_sum)
        df["espn_id"] = df["espn_id"].astype(str)
        df = df.drop_duplicates(subset=["espn_id"], keep="last").sort_values(["date", "espn_id"])
        return df[HISTORICAL_COLUMNS].reset_index(drop=True)

    def save_historical(self, games: Iterable[Game]) -> int:
        existing = self.load_historical()
        rows = [g.historical_row() for g in games if g.is_final and g.home_score is not None and g.away_score is not None]
        if not rows:
            return 0
        incoming = pd.DataFrame(rows)
        combined = pd.concat([existing, incoming], ignore_index=True)
        combined = combined.drop_duplicates(subset=["espn_id"], keep="last").sort_values(["date", "espn_id"])
        combined = combined[HISTORICAL_COLUMNS]
        atomic_write_csv(self.settings.historical_file, combined)
        log.info("Historical cache now has %d games (%d added/updated)", len(combined), len(rows))
        return len(rows)

    def drop_preseason_games(self) -> dict[str, Any]:
        """Remove legacy preseason rows so the cache matches the scraper's policy.

        Restricted to September/October dates before the known regular-season
        opener, so a wrong cutoff cannot silently delete regular-season games.
        """
        path = self.settings.historical_file
        if not path.exists():
            return {"removed": 0, "backup": "", "message": "No historical file to clean"}
        raw = pd.read_csv(path)
        dates = pd.to_datetime(raw["date"], errors="coerce")
        mask = pd.Series(False, index=raw.index)
        for year, opener in self.settings.regular_season_starts.items():
            mask |= (
                (dates.dt.year == year)
                & dates.dt.month.isin([9, 10])
                & (dates < pd.Timestamp(opener))
            )
        removed = int(mask.sum())
        if not removed:
            return {"removed": 0, "backup": "", "message": "No preseason games found"}
        backup = self.settings.cache_dir / f"historical_data.before_preseason_cleanup_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path.replace(backup)
        atomic_write_csv(path, raw[~mask])
        self.save_status(last_preseason_cleanup=datetime.now(timezone.utc).isoformat(), preseason_rows_removed=removed)
        log.info("Removed %d preseason games; original archived as %s", removed, backup.name)
        return {
            "removed": removed,
            "backup": backup.name,
            "message": f"Removed {removed} preseason games. Original saved as {backup.name}.",
        }

    def known_ids(self) -> set[str]:
        frame = self.load_historical()
        return set(frame["espn_id"].astype(str)) if not frame.empty else set()

    def repair_clipped_scores(self) -> dict[str, Any]:
        """Undo legacy 70-150 score clipping using the raw total still in the CSV.

        No network access. Rows where only one team was clipped are recovered
        exactly. Rows where both teams were clipped keep the correct total but
        their individual scores stay unknown, so they are reported as remaining.
        The original file is archived first.
        """
        path = self.settings.historical_file
        if not path.exists():
            return {"repaired": 0, "remaining": 0, "backup": "", "message": "No historical file to repair"}
        raw = pd.read_csv(path)
        for column in HISTORICAL_COLUMNS:
            if column not in raw.columns:
                raw[column] = pd.NA

        bounds = (70.0, 150.0)
        repaired = 0
        remaining = 0
        for index, row in raw.iterrows():
            home_clipped = row["home_score"] in bounds
            away_clipped = row["away_score"] in bounds
            if not (home_clipped or away_clipped):
                continue
            total = to_num(row["total_score"], float("nan"))
            if not is_finite(total):
                continue
            if home_clipped and away_clipped:
                remaining += 1  # total is kept, but the split cannot be recovered locally
                continue
            other = to_num(row["away_score"] if home_clipped else row["home_score"], float("nan"))
            restored = total - other
            if not is_finite(restored) or not (40 <= restored <= 200) or abs(restored - round(restored)) > 0.01:
                continue
            clipped_value = to_num(row["home_score"] if home_clipped else row["away_score"], float("nan"))
            if abs(restored - clipped_value) < 0.5:  # a genuine 150, not a clipped one
                continue
            raw.at[index, "home_score" if home_clipped else "away_score"] = float(round(restored))
            repaired += 1

        backup = self.settings.cache_dir / f"historical_data.before_repair_{datetime.now():%Y%m%d_%H%M%S}.csv"
        path.replace(backup)
        atomic_write_csv(path, raw[HISTORICAL_COLUMNS])
        self.save_status(last_score_repair=datetime.now(timezone.utc).isoformat(), scores_repaired=repaired)
        log.info("Repaired %d clipped scores; %d rows still need a boxscore split", repaired, remaining)
        return {
            "repaired": repaired,
            "remaining": remaining,
            "backup": backup.name,
            "message": f"Repaired {repaired} clipped scores. Original saved as {backup.name}.",
        }

    def last_game_date(self) -> datetime | None:
        frame = self.load_historical()
        if frame.empty:
            return None
        return pd.to_datetime(frame["date"].max()).to_pydatetime()

    # ------------------------------------------------------------------ predictions

    def load_predictions(self) -> pd.DataFrame:
        path = self.settings.predictions_file
        if not path.exists():
            return pd.DataFrame(columns=PREDICTION_COLUMNS)
        frame = pd.read_csv(path)
        for column in PREDICTION_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA
        return frame[PREDICTION_COLUMNS]

    def save_predictions(self, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        incoming = pd.DataFrame(rows)
        existing = self.load_predictions()
        combined = pd.concat([existing, incoming], ignore_index=True)
        combined = combined.drop_duplicates(subset=["game_id", "prediction_timestamp"], keep="last")
        atomic_write_csv(self.settings.predictions_file, combined[PREDICTION_COLUMNS])
        return len(rows)

    # ---------------------------------------------------------------------- backtest

    def load_backtest(self) -> pd.DataFrame:
        path = self.settings.backtest_file
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    def save_backtest(self, frame: pd.DataFrame) -> None:
        atomic_write_csv(self.settings.backtest_file, frame)

    # -------------------------------------------------------------------- my bets

    def load_bets(self) -> pd.DataFrame:
        path = self.settings.bets_file
        if not path.exists():
            return pd.DataFrame(columns=BET_COLUMNS)
        frame = pd.read_csv(path)
        for column in BET_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA
        return frame[BET_COLUMNS]

    def save_bets(self, rows: Iterable[dict[str, Any]]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        incoming = pd.DataFrame(rows).reindex(columns=BET_COLUMNS)
        existing = self.load_bets()
        combined = incoming if existing.empty else pd.concat([existing, incoming], ignore_index=True)
        atomic_write_csv(self.settings.bets_file, combined.reindex(columns=BET_COLUMNS))
        return len(rows)

    # ------------------------------------------------------------------------ status

    def load_status(self) -> dict[str, Any]:
        path = self.settings.status_file
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}

    def ensure_status(self) -> dict[str, Any]:
        status = self.load_status()
        if not status:
            status = self.save_status(initialized=True)
        return status

    def save_status(self, **updates: Any) -> dict[str, Any]:
        status = self.load_status()
        status.update(updates)
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(self.settings.status_file, status)
        return status

    def is_fresh(self, path: Path, ttl_minutes: int) -> bool:
        if not path.exists():
            return False
        age = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
        return age <= ttl_minutes * 60

    def clear(self, *, include_historical: bool = False, include_models: bool = False) -> list[str]:
        removed: list[str] = []
        for path in sorted(self.settings.cache_dir.glob("*")):
            if path.is_dir():
                continue
            if path == self.settings.historical_file and not include_historical:
                continue
            path.unlink(missing_ok=True)
            removed.append(str(path.relative_to(self.settings.root)))
        if include_models:
            for path in sorted(self.settings.model_dir.glob("*.pkl")):
                path.unlink(missing_ok=True)
                removed.append(str(path.relative_to(self.settings.root)))
        return removed

    def validate_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.validate_historical(frame)

    def health(self) -> dict[str, Any]:
        hist = self.settings.historical_file
        frame = self.load_historical()
        return {
            "historical_games": len(frame),
            "last_game": str(frame["date"].max()) if not frame.empty else "N/A",
            "historical_hash": file_hash(hist)[:12],
            "predictions": len(self.load_predictions()),
            "backtest_rows": len(self.load_backtest()),
            "bet_legs": len(self.load_bets()),
            "status": self.load_status(),
        }


def validate_historical_frame(frame: pd.DataFrame, settings: Settings = SETTINGS) -> pd.DataFrame:
    """Functional wrapper used by tests and scripts."""
    return CacheRepository(settings).validate_historical(frame)
