"""Central configuration. No other module reads environment variables directly."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# Load once, at import time, before anything reads os.environ.
load_dotenv(ROOT / ".env", override=False)


def _clean_secret(raw: str) -> str:
    """Strip the whitespace/quote artifacts that broke the legacy .env handling."""
    return raw.strip().strip('"').strip("'").strip()


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    cache_dir: Path = field(default_factory=lambda: ROOT / "cache")
    model_dir: Path = field(default_factory=lambda: ROOT / "models")
    log_dir: Path = field(default_factory=lambda: ROOT / "logs")
    fixture_dir: Path = field(default_factory=lambda: ROOT / "tests" / "fixtures")

    espn_base: str = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
    odds_base: str = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
    odds_api_key: str = field(default_factory=lambda: _clean_secret(os.getenv("ODDS_API_KEY", "")))

    eastern: ZoneInfo = field(default_factory=lambda: ZoneInfo("America/New_York"))

    http_timeout: float = 20.0
    http_retries: int = 3
    http_backoff: float = 1.0
    scrape_pause: float = 0.08  # polite, but far shorter than the legacy fixed sleeps

    # ESPN season types: 1 = preseason, 2 = regular, 3 = postseason.
    # Non-NBA opponents are always skipped because they cannot be resolved.
    include_preseason: bool = False
    full_scrape_seasons: int = 5
    # First day of each regular season. Used to identify preseason rows still
    # present in caches written by the legacy scraper.
    regular_season_starts: dict[int, str] = field(
        default_factory=lambda: {
            2021: "2021-10-19",
            2022: "2022-10-18",
            2023: "2023-10-24",
            2024: "2024-10-22",
            2025: "2025-10-21",
        }
    )

    # A prediction is "fresh" for 30 minutes; odds/injuries change during the day.
    prediction_ttl_minutes: int = 30
    market_ttl_minutes: int = 15

    # Model training
    test_fraction: float = 0.18
    val_fraction: float = 0.12
    cv_folds: int = 5
    keep_model_versions: int = 3
    random_seed: int = 42

    # Legitimate NBA scores (including overtime and historical lows) are never clipped.
    score_min: int = 40
    score_max: int = 200
    valid_quarters: int = 4

    def ensure_dirs(self) -> None:
        for path in (self.cache_dir, self.model_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def odds_enabled(self) -> bool:
        return bool(self.odds_api_key)

    @property
    def historical_file(self) -> Path:
        return self.cache_dir / "historical_data.csv"

    @property
    def todays_file(self) -> Path:
        return self.cache_dir / "todays_games.csv"

    @property
    def predictions_file(self) -> Path:
        return self.cache_dir / "predictions_history.csv"

    @property
    def backtest_file(self) -> Path:
        return self.cache_dir / "backtest_results.csv"

    @property
    def injury_history_file(self) -> Path:
        return self.cache_dir / "injury_history.csv"

    @property
    def injury_backfill_state_file(self) -> Path:
        return self.cache_dir / "injury_backfill_state.json"

    @property
    def player_logs_file(self) -> Path:
        return self.cache_dir / "player_game_logs.csv"

    @property
    def player_logs_state_file(self) -> Path:
        return self.cache_dir / "player_logs_state.json"

    @property
    def bets_file(self) -> Path:
        return self.cache_dir / "my_bets.csv"

    @property
    def status_file(self) -> Path:
        return self.cache_dir / "status.json"


SETTINGS = Settings()
