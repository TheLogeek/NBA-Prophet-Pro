"""Application orchestration. UI code calls only this facade."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import pandas as pd

from .config import Settings, SETTINGS
from .console import ConsoleProgress, FanoutProgress, Reporter, console_progress
from .data import PREDICTION_COLUMNS, CacheRepository
from .domain import Game, Prediction
from .espn import ESPNClient, ESPNError
from .evaluation import grade_bets, resolve_predictions, summarize, summarize_bets
from .features import FeatureEngineer
from .injury_history import attach_injury_columns, backfill_injury_reports, repair_injury_gaps
from .logging_setup import configure_logging, get_logger
from .modeling import ModelBundle, ModelTrainer, load_bundle, save_bundle
from .odds import OddsClient
from .player_logs import attach_severity_columns, backfill_player_logs, live_injury_frame
from .utils import file_hash, to_int, to_num

log = get_logger("services")
Progress = Callable[[str], None]


@dataclass
class SyncResult:
    added: int
    days: int
    message: str


@dataclass
class SyncJob:
    """Thread-safe-enough progress snapshot for a long full re-scrape."""

    running: bool = False
    done: bool = False
    message: str = ""
    added: int = 0
    error: str = ""
    current: int = 0
    total: int = 0
    started_at: str = ""
    finished_at: str = ""

    @property
    def progress(self) -> float:
        return self.current / self.total if self.total else 0.0


@dataclass
class SystemState:
    status: str  # needs_data | needs_training | stale_model | ready
    historical_games: int
    last_game: str
    model_version: str
    predictions_today: int
    needs_sync: bool
    needs_training: bool
    notices: list[str]

    @property
    def headline(self) -> str:
        return {
            "needs_data": "Historical data is empty — a full ESPN re-scrape starts automatically at launch.",
            "needs_training": "Historical data is ready, but no model is trained yet.",
            "stale_model": "A model exists, but the dataset changed since training.",
            "ready": "System ready.",
        }.get(self.status, self.status)


class AppService:
    def __init__(self, settings: Settings = SETTINGS) -> None:
        self.settings = settings
        configure_logging(settings)
        self.repo = CacheRepository(settings)
        self.espn = ESPNClient(settings)
        self.odds = OddsClient(settings)
        self.features = FeatureEngineer(settings)
        self.trainer = ModelTrainer(settings)
        self.bundle: ModelBundle | None = None
        self.job = SyncJob()

    @staticmethod
    def _progress(label: str, progress: Progress | None = None) -> Reporter:
        """Always report to the terminal, and to the UI too when it supplies one."""
        console = console_progress(label)
        if progress is None:
            return console
        if isinstance(progress, (ConsoleProgress, FanoutProgress)):
            return progress
        return FanoutProgress(console, progress)

    @staticmethod
    def _finish(report: Reporter, message: str) -> None:
        finish = getattr(report, "done", None)
        if finish:
            finish(message)
        else:
            report(message)

    @staticmethod
    def _fail(report: Reporter, message: str) -> None:
        fail = getattr(report, "error", None)
        if fail:
            fail(message)
        else:
            report(message)

    # ------------------------------------------------------------------- bootstrap

    def bootstrap(self) -> SystemState:
        """Local-only startup: inspect files, decide state, never block on network."""
        self.bundle = load_bundle(self.settings)
        self.repo.ensure_status()
        self.state = self.assess()
        log.info("Startup state: %s — %s", self.state.status, self.state.headline)
        return self.state

    @property
    def is_trained(self) -> bool:
        return self.bundle is not None

    def assess(self, day: date | None = None) -> SystemState:
        """Decide what the app needs based only on local artifacts."""
        day = day or date.today()
        health = self.repo.health()
        games = int(health.get("historical_games", 0))
        last_game = str(health.get("last_game", "N/A"))
        model_version = self.bundle.version if self.bundle else "Not trained"
        notices: list[str] = []

        needs_sync = False
        if games:
            try:
                last_date = datetime.fromisoformat(last_game).date()
                offseason = day.month in (7, 8, 9) and last_date.month >= 6
                needs_sync = (day - last_date).days > 2 and not offseason
                if offseason:
                    notices.append("Offseason: daily games resume in October; no sync needed yet.")
                elif needs_sync:
                    notices.append(f"Last cached game is {last_game}; new results may be available.")
            except ValueError:
                notices.append("Could not read the last cached game date.")
        if self.job.running:
            notices.append(self.job.message)

        needs_training = self.bundle is None
        if needs_training:
            notices.append("No trained model found in models/.")
        elif self.bundle and self.bundle.metadata.get("data_hash"):
            current_hash = file_hash(self.settings.historical_file)
            if self.bundle.metadata["data_hash"] != current_hash:
                notices.append("Model was trained on an older version of the historical dataset.")

        predictions_today = 0
        saved = self.repo.load_predictions()
        if not saved.empty and "date" in saved.columns:
            predictions_today = int((saved["date"] == day.isoformat()).sum())

        if games == 0:
            status = "needs_data"
        elif needs_training:
            status = "needs_training"
        elif any("older version" in note for note in notices):
            status = "stale_model"
        else:
            status = "ready"

        return SystemState(
            status=status,
            historical_games=games,
            last_game=last_game,
            model_version=model_version,
            predictions_today=predictions_today,
            needs_sync=needs_sync,
            needs_training=needs_training,
            notices=notices,
        )

    # ----------------------------------------------------------------------- data

    def sync_history(
        self,
        progress: Progress | None = None,
        force: bool = False,
        start_override: date | None = None,
    ) -> SyncResult:
        report = self._progress("SYNC", progress)
        last = self.repo.last_game_date()
        start = start_override or ((last.date() + timedelta(days=1)) if last else date.today() - timedelta(days=365 * self.settings.full_scrape_seasons))
        end = date.today()
        if start > end and not force:
            message = "Historical cache is already up to date"
            self._finish(report, message)
            log.info(message)
            return SyncResult(0, 0, message)
        report(f"Fetching final games from {start} to {end}...")
        try:
            games = self.espn.fetch_finished_games(
                start, end,
                known_ids=self.repo.known_ids() if (last and not force) else set(),
                progress=lambda done, total, phase: self._fetch_progress(report, done, total, phase),
            )
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("History sync failed: %s", exc)
            raise
        added = self.repo.save_historical(games)
        self.repo.save_status(last_historical_sync=datetime.now(timezone.utc).isoformat(), games_added=added)
        result = SyncResult(added, (end - start).days + 1, f"Synced {added} new games")
        self._finish(report, result.message)
        log.info("History sync complete: %s", result.message)
        return result

    def repair_clipped_scores(self, progress: Progress | None = None) -> dict[str, Any]:
        """Local, offline repair of legacy clipped scores; archives the original."""
        report = self._progress("REPAIR", progress)
        report("Scanning historical cache for clipped scores...")
        try:
            result = self.repo.repair_clipped_scores()
            if result.get("repaired"):
                # The dataset fingerprint changed, so an existing model is now stale.
                self.state = self.assess()
            self._finish(report, result["message"])
            return result
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Score repair failed: %s", exc)
            raise

    def drop_preseason_games(self, progress: Progress | None = None) -> dict[str, Any]:
        """Offline cleanup of legacy preseason rows; archives the original."""
        report = self._progress("CLEANUP", progress)
        report("Scanning historical cache for preseason games...")
        try:
            result = self.repo.drop_preseason_games()
            if result.get("removed"):
                self.state = self.assess()
            self._finish(report, result["message"])
            return result
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Preseason cleanup failed: %s", exc)
            raise

    def _fetch_progress(self, report: Reporter, done: int, total: int, phase: str) -> None:
        self.job.current, self.job.total = done, total
        self.job.message = f"{phase}: {done}/{total}"
        report(self.job.message)

    def start_full_rescrape(self) -> SyncJob:
        """Archive the current dataset and rebuild it from ESPN in the background.

        Used automatically when the app launches with no historical data, and
        manually from Data & models to repair old clipped-score data.
        """
        if self.job.running:
            return self.job
        source = self.settings.historical_file
        if source.exists():
            backup = self.settings.cache_dir / f"historical_data.backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
            source.replace(backup)
            log.info("Archived existing historical data to %s", backup.name)
        self.job = SyncJob(
            running=True,
            message="Starting full ESPN re-scrape — this can take over an hour.",
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        thread = Thread(target=self._run_full_scrape, name="nba-full-scrape", daemon=True)
        thread.start()
        return self.job

    def _run_full_scrape(self) -> None:
        job = self.job
        try:
            start = date.today() - timedelta(days=365 * self.settings.full_scrape_seasons)
            reporter = console_progress("FULL SCRAPE")
            reporter("Starting full ESPN re-scrape; this can take over an hour")
            result = self.sync_history(progress=reporter, force=True, start_override=start)
            reporter.done(result.message)
            job.added = result.added
            job.message = result.message
        except Exception as exc:  # surfaced in the UI, never swallowed
            job.error = str(exc)
            job.message = f"Full scrape failed: {exc}"
            log.error("Full scrape failed: %s", exc)
        finally:
            job.running = False
            job.done = True
            job.finished_at = datetime.now(timezone.utc).isoformat()
            self.repo.save_status(last_full_scrape=job.finished_at, full_scrape_added=job.added, full_scrape_error=job.error)

    def get_todays_games(self, day: date | None = None, progress: Progress | None = None) -> list[Game]:
        day = day or date.today()
        report = self._progress("FETCH", progress)
        try:
            report(f"Fetching ESPN scoreboard for {day}...")
            games = self.espn.scoreboard(day)
            if not games:
                log.info("No ESPN events for %s", day)
                self._finish(report, f"No ESPN games for {day}")
                return []
            report(f"Found {len(games)} game(s); fetching injury report...")
            try:
                injuries = self.espn.injuries()
                for game in games:
                    game.injuries_home = injuries.get(game.home.id, [])
                    game.injuries_away = injuries.get(game.away.id, [])
            except ESPNError as exc:
                log.warning("Injury feed unavailable: %s", exc)
                report("Injury feed unavailable; continuing without injuries")
            report(f"Checking market lines for {len(games)} game(s)...")
            enriched = self.odds.apply(games, day)
            if enriched:
                report(f"Added market lines for {enriched} game(s)")
            self._finish(report, f"Fetched {len(games)} game(s) for {day}")
            return games
        except Exception as exc:
            self._fail(report, str(exc))
            raise

    # ---------------------------------------------------------------- predictions

    def generate_predictions(
        self,
        games: list[Game],
        progress: Progress | None = None,
        day: date | None = None,
    ) -> list[Prediction]:
        if self.bundle is None:
            raise RuntimeError("No trained model available")
        report = self._progress("PREDICT", progress)
        targets = pd.DataFrame(
            [
                {
                    "date": g.date.isoformat(),
                    "home_team": g.home.name,
                    "away_team": g.away.name,
                    "espn_id": g.game_id,
                    "season": g.season,
                    **g.injury_row(),
                    "home_inj_listed": float(len(g.injuries_home)),
                    "away_inj_listed": float(len(g.injuries_away)),
                    "home_inj_report_available": 1.0,
                    "away_inj_report_available": 1.0,
                    **g.market_row(),
                }
                for g in games
            ]
        )
        targets = attach_severity_columns(
            targets, self.settings, injuries=live_injury_frame(games)
        )
        history = self.repo.load_historical()
        if history.empty:
            raise RuntimeError("No historical data available for features")
        # Never let a result from the target date (or later) feed a prediction.
        first_target_day = min(g.date for g in games)
        history = history[pd.to_datetime(history["date"]).dt.date < first_target_day]
        if history.empty:
            raise RuntimeError("No historical games before the selected date")
        report(f"Building features for {len(games)} games in one batch...")
        X = self.features.build(history, targets, interleave=False)
        report("Running ensemble inference...")
        output = self.bundle.predict_features(X)

        now = datetime.now(timezone.utc)
        # Typical historical miss gives users an honest, plain-language range.
        typical_error = to_num((self.bundle.metrics.get("total") or {}).get("mae"), 0.0)
        predictions: list[Prediction] = []
        # Injuries are model inputs (counts + real severity features). The model
        # is the only place injury impact is estimated; no post-hoc adjustment
        # is applied here, because a hard-coded constant cannot represent which
        # players are out or how a team replaces them.
        for i, game in enumerate(games):
            home_score = float(output["home"][i])
            away_score = float(output["away"][i])
            direct = float(output["pred_total_direct"][i])
            summed = home_score + away_score
            weight = self.bundle.targets["total"].direct_weight
            total = weight * direct + (1.0 - weight) * summed
            notes = "; ".join(
                [f"{game.home.abbreviation}: {i.label}" for i in game.injuries_home if i.status.lower().startswith(("out", "doubt", "quest"))][:3]
                + [f"{game.away.abbreviation}: {i.label}" for i in game.injuries_away if i.status.lower().startswith(("out", "doubt", "quest"))][:3]
            )
            # Persist the same structured injury counts the model consumed, so
            # the saved history stays auditable instead of leaving them blank.
            injury = game.injury_row()
            predictions.append(
                Prediction(
                    game_id=game.game_id,
                    date=game.date,
                    home_team=game.home.name,
                    away_team=game.away.name,
                    pred_home_score=round(home_score, 1),
                    pred_away_score=round(away_score, 1),
                    pred_total=round(total, 1),
                    pred_total_direct=round(direct, 1),
                    pred_total_sum=round(summed, 1),
                    pred_ht_home=round(float(output["ht_home"][i]), 1),
                    pred_ht_away=round(float(output["ht_away"][i]), 1),
                    pred_ht_total=round(float(output["pred_ht_total"][i]), 1),
                    home_win_prob=round(float(output["home_win_prob"][i]), 4),
                    agreement=round(float(output["agreement"][i]), 4),
                    typical_error=round(typical_error, 1),
                    over_line=game.over_line,
                    over_price=game.over_price,
                    under_price=game.under_price,
                    start_utc=game.start_utc,
                    game_time=_display_time(game.start_utc, self.settings),
                    **injury,
                    injury_notes=notes,
                    model_version=self.bundle.version,
                    prediction_timestamp=now,
                )
            )
        self.repo.save_predictions([p.to_row() for p in predictions])
        self.repo.save_status(last_prediction_run=now.isoformat(), predictions=len(predictions))
        self._finish(report, f"Saved {len(predictions)} predictions")
        return predictions

    def load_cached_predictions(self, day: date | None = None) -> list[Prediction]:
        frame = self.repo.load_predictions()
        if frame.empty:
            return []
        if day is not None and "date" in frame.columns:
            frame = frame[frame["date"] == day.isoformat()]
        if frame.empty:
            return []
        ts = pd.to_datetime(frame["prediction_timestamp"], errors="coerce")
        frame = frame.sort_values("prediction_timestamp").drop_duplicates("game_id", keep="last")
        return [_prediction_from_row(row) for _, row in frame.iterrows()]

    # -------------------------------------------------------------------- training

    def train(self, progress: Progress | None = None) -> ModelBundle:
        report = self._progress("TRAIN", progress)
        try:
            history = self.repo.load_historical()
            if history.empty:
                raise RuntimeError("No historical data to train on")
            report(f"Loaded {len(history)} historical game(s)")
            history = attach_injury_columns(history, self.settings)
            injury_coverage = int(history.get("home_inj_report_available", pd.Series(dtype=float)).sum())
            report(
                f"Audited injury reports mapped to {injury_coverage} of {len(history)} game(s); "
                "unverified games keep an explicit missing-data flag."
            )
            history = attach_severity_columns(history, self.settings)
            report("Building leakage-safe features for all games...")
            features = self.features.build(history, history, interleave=True)
            report(f"Feature matrix ready ({features.shape[1]} columns); starting model fits...")
            bundle = self.trainer.train(history, features, progress=report)
            # Fingerprint the exact dataset used, so startup can flag a stale model.
            bundle.metadata["data_hash"] = file_hash(self.settings.historical_file)
            save_bundle(bundle, self.settings)
            # Re-load through the current module classes so later predictions
            # never keep a stale dataclass identity from the training thread.
            self.bundle = load_bundle(self.settings) or bundle
            self.repo.save_status(last_training=bundle.version, model_version=bundle.version)
            self._finish(report, f"Training complete - model {bundle.version}")
            return bundle
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Training failed: %s", exc)
            raise

    def backfill_injury_history(
        self,
        start: date,
        end: date,
        progress: Progress | None = None,
        replace_existing: bool = False,
        resume: bool = True,
        max_days: int | None = None,
    ) -> dict[str, Any]:
        """Manual-only official NBA injury PDF backfill. No launch-time network."""
        report = self._progress("INJURIES", progress)
        try:
            report("Loading historical game dates for exact matchup mapping...")
            history = self.repo.load_historical()
            result = backfill_injury_reports(
                start,
                end,
                history,
                self.settings,
                progress=report,
                replace_existing=replace_existing,
                resume=resume,
                max_days=max_days,
            )
            self.repo.save_status(
                last_injury_backfill=datetime.now(timezone.utc).isoformat(),
                injury_games_mapped=result["mapped_games"],
                injury_coverage_pct=result["coverage_pct"],
            )
            self._finish(report, result["message"])
            return result
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Injury backfill failed: %s", exc)
            raise

    def repair_injury_gaps(
        self,
        start: date,
        end: date,
        progress: Progress | None = None,
        max_dates: int | None = None,
        retry_repaired: bool = False,
    ) -> dict[str, Any]:
        """Recover games skipped by the old tip-time parser. Manual-only."""
        report = self._progress("REPAIR", progress)
        try:
            report("Loading game dates and saved PDF URLs...")
            history = self.repo.load_historical()
            result = repair_injury_gaps(
                start,
                end,
                history,
                self.settings,
                progress=report,
                max_dates=max_dates,
                retry_repaired=retry_repaired,
            )
            self._finish(report, result["message"])
            return result
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Injury gap repair failed: %s", exc)
            raise

    def backfill_player_logs(
        self,
        start: date,
        end: date,
        progress: Progress | None = None,
        max_games: int | None = None,
    ) -> dict[str, Any]:
        """Fetch real ESPN boxscores for pre-game PPG. Manual-only."""
        report = self._progress("PLAYER LOGS", progress)
        try:
            report("Loading finished games and saved player-log state...")
            history = self.repo.load_historical()
            result = backfill_player_logs(
                start,
                end,
                history,
                self.settings,
                progress=report,
                max_games=max_games,
            )
            self._finish(report, result["message"])
            return result
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Player log backfill failed: %s", exc)
            raise

    # -------------------------------------------------------------------- backtest

    def run_backtest(self, progress: Progress | None = None) -> pd.DataFrame:
        report = self._progress("BACKTEST", progress)
        try:
            report("Loading saved predictions and final scores...")
            predictions = self.repo.load_predictions()
            history = self.repo.load_historical()
            report(f"Resolving {len(predictions)} saved prediction(s)...")
            resolved = resolve_predictions(predictions, history, self.settings)
            if not resolved.empty:
                existing = self.repo.load_backtest()
                if not existing.empty and "prediction_timestamp" in existing.columns:
                    combined = pd.concat([existing, resolved], ignore_index=True)
                    combined = combined.drop_duplicates(subset=["game_id", "prediction_timestamp"], keep="last")
                else:
                    combined = resolved
                self.repo.save_backtest(combined)
                self.repo.save_status(last_backtest=datetime.now(timezone.utc).isoformat())
            frame = self.repo.load_backtest()
            self._finish(report, f"Backtest ready - {len(frame)} graded row(s)")
            return frame
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Backtest failed: %s", exc)
            raise

    def backtest_summary(self) -> dict[str, Any]:
        return summarize(self.repo.load_backtest(), self.settings)

    # ------------------------------------------------------------------- my bets

    def save_bet_slip(
        self,
        legs: list[dict[str, Any]],
        stake: float,
        note: str = "",
    ) -> str:
        """Store the bets the user actually placed, separate from model predictions."""
        if not legs:
            raise ValueError("A bet slip needs at least one leg")
        slip_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + uuid4().hex[:6]
        placed_at = datetime.now(timezone.utc).isoformat()
        rows: list[dict[str, Any]] = []
        for index, leg in enumerate(legs, start=1):
            rows.append(
                {
                    "slip_id": slip_id,
                    "placed_at": placed_at,
                    "stake": stake,
                    "leg_no": index,
                    "game_id": str(leg.get("game_id") or ""),
                    "date": str(leg.get("date") or ""),
                    "home_team": str(leg.get("home_team") or ""),
                    "away_team": str(leg.get("away_team") or ""),
                    "bet_type": str(leg.get("bet_type") or "").upper(),
                    "selection": str(leg.get("selection") or ""),
                    "line": leg.get("line"),
                    "odds": leg.get("odds"),
                    "pred_winner": str(leg.get("pred_winner") or ""),
                    "pred_total": leg.get("pred_total"),
                    "model_version": str(leg.get("model_version") or ""),
                    "note": note,
                }
            )
        saved = self.repo.save_bets(rows)
        if saved != len(rows):
            raise RuntimeError(f"Expected to save {len(rows)} bet legs, saved {saved}")
        self.repo.save_status(last_bet=placed_at)
        log.info("Saved bet slip %s with %d leg(s)", slip_id, len(rows))
        return slip_id

    def my_bets(self) -> pd.DataFrame:
        return grade_bets(self.repo.load_bets(), self.repo.load_historical())

    def bet_summary(self) -> dict[str, Any]:
        return summarize_bets(self.my_bets())

    # ------------------------------------------------------------------ miscellany

    def metrics(self) -> dict[str, Any] | None:
        return self.bundle.metrics if self.bundle else None

    def feature_importance(self) -> list[dict[str, Any]]:
        if not self.bundle:
            return []
        return self.bundle.metadata.get("feature_importance", [])

    def health(self) -> dict[str, Any]:
        data = self.repo.health()
        data.update(
            {
                "model_version": self.bundle.version if self.bundle else "Not trained",
                "odds_enabled": self.odds.enabled,
            }
        )
        return data

    def clear_cache(
        self,
        *,
        include_historical: bool = False,
        include_models: bool = False,
        progress: Progress | None = None,
    ) -> list[str]:
        report = self._progress("CACHE", progress)
        try:
            report("Clearing selected cache files...")
            removed = self.repo.clear(include_historical=include_historical, include_models=include_models)
            if include_models:
                self.bundle = None
            log.info("Cleared %d cache entries", len(removed))
            self._finish(report, f"Cleared {len(removed)} cache file(s)")
            return removed
        except Exception as exc:
            self._fail(report, str(exc))
            log.error("Cache clear failed: %s", exc)
            raise


def _display_time(value: datetime | None, settings: Settings) -> str:
    if value is None:
        return "Time TBD"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(settings.eastern).strftime("%I:%M %p ET").lstrip("0")


def _prediction_from_row(row: pd.Series) -> Prediction:
    start = row.get("start_utc")
    try:
        start_dt = datetime.fromisoformat(str(start)) if pd.notna(start) and str(start) else None
    except ValueError:
        start_dt = None
    stamp = row.get("prediction_timestamp")
    try:
        stamp_dt = datetime.fromisoformat(str(stamp)) if pd.notna(stamp) and str(stamp) else None
    except ValueError:
        stamp_dt = None
    return Prediction(
        game_id=str(row["game_id"]),
        date=datetime.fromisoformat(str(row["date"])).date(),
        home_team=str(row["home_team"]),
        away_team=str(row["away_team"]),
        pred_home_score=to_num(row.get("pred_home_score")),
        pred_away_score=to_num(row.get("pred_away_score")),
        pred_total=to_num(row.get("pred_total")),
        pred_total_direct=to_num(row.get("pred_total_direct")),
        pred_total_sum=to_num(row.get("pred_total_sum")),
        pred_ht_home=to_num(row.get("pred_ht_home")),
        pred_ht_away=to_num(row.get("pred_ht_away")),
        pred_ht_total=to_num(row.get("pred_ht_total")),
        home_win_prob=to_num(row.get("home_win_prob"), 0.5),
        agreement=to_num(row.get("agreement")),
        typical_error=to_num(row.get("typical_error")),
        over_line=to_num(row.get("over_line")) if pd.notna(row.get("over_line")) else None,
        over_price=to_num(row.get("over_price")) if pd.notna(row.get("over_price")) else None,
        under_price=to_num(row.get("under_price")) if pd.notna(row.get("under_price")) else None,
        start_utc=start_dt,
        game_time=str(row.get("game_time") or ""),
        home_inj_out=to_int(row.get("home_inj_out")),
        home_inj_doubtful=to_int(row.get("home_inj_doubtful")),
        home_inj_questionable=to_int(row.get("home_inj_questionable")),
        home_inj_key_out=to_int(row.get("home_inj_key_out")),
        home_inj_notes=str(row.get("home_inj_notes") or ""),
        away_inj_out=to_int(row.get("away_inj_out")),
        away_inj_doubtful=to_int(row.get("away_inj_doubtful")),
        away_inj_questionable=to_int(row.get("away_inj_questionable")),
        away_inj_key_out=to_int(row.get("away_inj_key_out")),
        away_inj_notes=str(row.get("away_inj_notes") or ""),
        injury_adj_home=to_num(row.get("injury_adj_home")),
        injury_adj_away=to_num(row.get("injury_adj_away")),
        injury_notes=str(row.get("injury_notes") or ""),
        model_version=str(row.get("model_version") or ""),
        prediction_timestamp=stamp_dt,
    )
