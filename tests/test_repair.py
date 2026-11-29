"""Offline repair of legacy clipped scores (no ESPN access)."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from nba_prophet.config import SETTINGS
from nba_prophet.data import CacheRepository
from nba_prophet.domain import HISTORICAL_COLUMNS


def make_cache(tmp_path) -> CacheRepository:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    settings.ensure_dirs()
    return CacheRepository(settings)


def seed_file(repo: CacheRepository, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    for column in HISTORICAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0
    frame[HISTORICAL_COLUMNS].to_csv(repo.settings.historical_file, index=False)


def row(espn_id: str, home: int, away: int, total: int) -> dict:
    return {
        "espn_id": espn_id,
        "date": "2026-01-01",
        "home_team": "Home Team",
        "away_team": "Away Team",
        "home_score": home,
        "away_score": away,
        "total_score": total,
        "season": 2025,
        "home_ht_score": 0,
        "away_ht_score": 0,
    }


def test_repair_recovers_single_clipped_scores_and_archives_original(tmp_path) -> None:
    repo = make_cache(tmp_path)
    seed_file(repo, [
        row("normal", 110, 100, 210),
        row("home-clipped", 150, 100, 257),
        row("away-clipped", 103, 150, 260),
        row("both-clipped", 150, 150, 351),
        row("genuine-150", 150, 110, 260),
    ])

    result = repo.repair_clipped_scores()
    assert result["repaired"] == 2
    assert result["remaining"] == 1
    assert (repo.settings.cache_dir / result["backup"]).exists()

    fixed = repo.load_historical().set_index("espn_id")
    assert fixed.loc["home-clipped", "home_score"] == 157
    assert fixed.loc["away-clipped", "away_score"] == 157
    assert fixed.loc["normal", "home_score"] == 110
    assert fixed.loc["genuine-150", "home_score"] == 150
    assert fixed.loc["both-clipped", "total_score"] == 351
    assert fixed.loc["home-clipped", "home_score"] + fixed.loc["home-clipped", "away_score"] == 257

    archived = pd.read_csv(repo.settings.cache_dir / result["backup"])
    assert archived.loc[archived["espn_id"] == "home-clipped", "home_score"].iloc[0] == 150


def test_repair_is_idempotent(tmp_path) -> None:
    repo = make_cache(tmp_path)
    seed_file(repo, [row("home-clipped", 150, 100, 257)])
    first = repo.repair_clipped_scores()
    second = repo.repair_clipped_scores()
    assert first["repaired"] == 1
    assert second["repaired"] == 0


def test_preseason_cleanup_removes_only_legacy_preseason(tmp_path) -> None:
    repo = make_cache(tmp_path)
    seed_file(repo, [
        {**row("pre-2024", 100, 90, 190), "date": "2024-10-10"},
        {**row("reg-2024", 100, 90, 190), "date": "2024-10-22"},
        {**row("winter-2024", 100, 90, 190), "date": "2025-01-15"},
        {**row("pre-2025", 100, 90, 190), "date": "2025-10-10"},
        {**row("reg-2025", 100, 90, 190), "date": "2025-10-21"},
    ])

    result = repo.drop_preseason_games()
    assert result["removed"] == 2
    assert (repo.settings.cache_dir / result["backup"]).exists()
    assert set(repo.load_historical()["espn_id"]) == {"reg-2024", "winter-2024", "reg-2025"}
    assert len(pd.read_csv(repo.settings.cache_dir / result["backup"])) == 5
