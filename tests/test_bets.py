"""Personal bet log: stored lines, odds and stakes, graded separately from the model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from nba_prophet.config import SETTINGS
from nba_prophet.data import CacheRepository
from nba_prophet.evaluation import grade_bets, summarize_bets
from nba_prophet.services import AppService


def historical() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"espn_id": "g1", "home_score": 86, "away_score": 104},
            {"espn_id": "g2", "home_score": 116, "away_score": 131},
        ]
    )


def bet_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "slip_id": "single", "placed_at": "2026-11-25T09:00:00+00:00", "stake": 200.0,
                "leg_no": 1, "game_id": "g1", "date": "2026-11-24",
                "home_team": "Orlando Magic", "away_team": "Detroit Pistons",
                "bet_type": "UNDER", "selection": "UNDER", "line": 230.5, "odds": -110.0, "note": "cushion",
            },
            {
                "slip_id": "combo", "placed_at": "2026-11-25T09:00:00+00:00", "stake": 200.0,
                "leg_no": 1, "game_id": "g1", "date": "2026-11-24",
                "home_team": "Orlando Magic", "away_team": "Detroit Pistons",
                "bet_type": "WINNER", "selection": "Detroit Pistons", "line": None, "odds": -110.0, "note": "",
            },
            {
                "slip_id": "combo", "placed_at": "2026-11-25T09:00:00+00:00", "stake": 200.0,
                "leg_no": 2, "game_id": "g2", "date": "2026-11-24",
                "home_team": "Washington Wizards", "away_team": "Boston Celtics",
                "bet_type": "OVER", "selection": "OVER", "line": 203.5, "odds": 100.0, "note": "",
            },
            {
                "slip_id": "pending", "placed_at": "2026-11-26T09:00:00+00:00", "stake": 100.0,
                "leg_no": 1, "game_id": "g3", "date": "2026-11-25",
                "home_team": "Denver Nuggets", "away_team": "Dallas Mavericks",
                "bet_type": "UNDER", "selection": "UNDER", "line": 220.5, "odds": -110.0, "note": "",
            },
            {
                "slip_id": "push", "placed_at": "2026-11-25T09:00:00+00:00", "stake": 100.0,
                "leg_no": 1, "game_id": "g1", "date": "2026-11-24",
                "home_team": "Orlando Magic", "away_team": "Detroit Pistons",
                "bet_type": "OVER", "selection": "OVER", "line": 190.0, "odds": -110.0, "note": "",
            },
            {
                "slip_id": "loss", "placed_at": "2026-11-25T09:00:00+00:00", "stake": 100.0,
                "leg_no": 1, "game_id": "g1", "date": "2026-11-24",
                "home_team": "Orlando Magic", "away_team": "Detroit Pistons",
                "bet_type": "OVER", "selection": "OVER", "line": 250.0, "odds": -110.0, "note": "",
            },
        ]
    )


def test_bet_grades_use_the_players_line_not_the_app_line() -> None:
    graded = grade_bets(bet_rows(), historical()).set_index("slip_id")

    assert graded.loc["single", "result"] == "win"
    assert graded.loc["single", "details"] == "UNDER 230.5 ✅"
    assert abs(float(graded.loc["single", "profit"]) - (200.0 * 100.0 / 110.0)) < 0.01

    assert graded.loc["combo", "legs"] == 2
    assert graded.loc["combo", "result"] == "win"
    expected = 200.0 * ((1 + 100.0 / 110.0) * (1 + 100.0 / 100.0) - 1)
    assert abs(float(graded.loc["combo", "profit"]) - expected) < 0.01

    assert graded.loc["pending", "result"] == "pending"
    assert pd.isna(graded.loc["pending", "profit"])
    assert graded.loc["push", "result"] == "push"
    assert float(graded.loc["push", "profit"]) == 0.0
    assert graded.loc["loss", "result"] == "loss"
    assert float(graded.loc["loss", "profit"]) == -100.0


def test_bet_summary_counts_settled_bets() -> None:
    stats = summarize_bets(grade_bets(bet_rows(), historical()))

    assert stats["bets"] == 5
    assert stats["settled"] == 4
    assert stats["wins"] == 2
    assert stats["losses"] == 1
    assert stats["pushes"] == 1
    assert stats["pending"] == 1
    assert stats["stake"] == 500.0
    assert stats["profit"] is not None and stats["profit"] > 0
    assert stats["roi_per_100"] is not None and stats["roi_per_100"] > 0
    assert stats["hit_rate"] is not None and abs(float(stats["hit_rate"]) - 2 / 3) < 1e-9


def test_bet_log_persists_legs(tmp_path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    repo = CacheRepository(settings)
    rows = bet_rows().head(2).to_dict("records")

    assert repo.save_bets(rows) == 2
    loaded = repo.load_bets()

    assert len(loaded) == 2
    assert set(loaded["slip_id"]) == {"single", "combo"}
    assert "odds" in loaded.columns


def test_service_saves_and_grades_a_bet_slip(tmp_path) -> None:
    settings = replace(
        SETTINGS,
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "models",
        log_dir=tmp_path / "logs",
    )
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{
            "espn_id": "g1",
            "date": "2026-11-24",
            "home_team": "Orlando Magic",
            "away_team": "Detroit Pistons",
            "home_score": 86,
            "away_score": 104,
        }]
    ).to_csv(settings.historical_file, index=False)

    service = AppService(settings)
    slip_id = service.save_bet_slip(
        [{
            "game_id": "g1",
            "date": "2026-11-24",
            "home_team": "Orlando Magic",
            "away_team": "Detroit Pistons",
            "bet_type": "UNDER",
            "selection": "UNDER",
            "line": 230.5,
            "odds": -110.0,
            "pred_winner": "Detroit Pistons",
            "pred_total": 190.4,
            "model_version": "test-model",
        }],
        stake=200.0,
        note="cushion",
    )

    graded = service.my_bets()
    summary = service.bet_summary()

    assert len(slip_id) > 6
    assert len(graded) == 1
    assert graded.iloc[0]["result"] == "win"
    assert graded.iloc[0]["details"] == "UNDER 230.5 ✅"
    assert summary["bets"] == 1
    assert summary["profit"] is not None and summary["profit"] > 0
