from __future__ import annotations

import numpy as np
import pandas as pd

from nba_prophet.data import validate_historical_frame
from nba_prophet.evaluation import resolve_predictions, summarize
from nba_prophet.services import _injury_adjustment
from nba_prophet.domain import Injury


def prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"game_id": "1", "date": "2026-04-26", "home_team": "A", "away_team": "B",
             "pred_total": 220.0, "pred_home_score": 110.0, "pred_away_score": 110.0,
             "pred_ht_total": 105.0, "home_win_prob": 0.7, "agreement": 0.6,
             "line": np.nan, "over_under": "UNDER", "over_price": -110.0, "under_price": -110.0,
             "prediction_timestamp": "2026-04-26T12:00:00+00:00", "is_resolved": False},
            {"game_id": "2", "date": "2026-04-26", "home_team": "C", "away_team": "D",
             "pred_total": 200.0, "pred_home_score": 100.0, "pred_away_score": 100.0,
             "pred_ht_total": 95.0, "home_win_prob": 0.8, "agreement": 0.7,
             "line": 210.0, "over_under": "UNDER", "over_price": -110.0, "under_price": -110.0,
             "prediction_timestamp": "2026-04-26T12:00:00+00:00", "is_resolved": False},
        ]
    )


def historical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"espn_id": "1", "home_score": 100, "away_score": 90, "home_ht_score": 50, "away_ht_score": 45, "date": "2026-04-26"},
            {"espn_id": "2", "home_score": 95, "away_score": 100, "home_ht_score": 48, "away_ht_score": 50, "date": "2026-04-26"},
        ]
    )


def test_missing_line_is_not_graded() -> None:
    resolved = resolve_predictions(prediction_frame(), historical_frame())
    assert resolved.loc[resolved["game_id"] == "1", "ou_correct"].isna().all()
    assert resolved.loc[resolved["game_id"] == "2", "ou_correct"].notna().all()
    assert resolved.loc[resolved["game_id"] == "2", "ou_correct"].iloc[0] == 1.0
    assert resolved.loc[resolved["game_id"] == "1", "winner_correct"].iloc[0] == 1.0
    stats = summarize(resolved)
    assert stats["ou_graded"] == 1
    assert stats["ou_hit_rate"] == 1.0


def test_roi_uses_american_odds_per_100_staked() -> None:
    def roi(odds: float, outcomes: list[float]) -> float:
        frame = pd.DataFrame(
            {
                "line": [200.0] * len(outcomes),
                "over_under": ["UNDER"] * len(outcomes),
                "over_price": [odds] * len(outcomes),
                "under_price": [odds] * len(outcomes),
                "ou_correct": outcomes,
                "is_resolved": [True] * len(outcomes),
            }
        )
        value = summarize(frame)["roi_per_100"]
        assert value is not None
        return float(value)

    # Stake 100. A -110 win returns 90.91 profit; a loss costs 100.
    assert abs(roi(-110.0, [1.0, 0.0]) - (-4.545454545454545)) < 1e-6
    # A +150 win returns 150 profit; a loss costs 100.
    assert abs(roi(150.0, [1.0, 0.0]) - 25.0) < 1e-6


def test_injury_adjustment_is_bounded_and_negative() -> None:
    many = [Injury(team_id="1", player=f"P{i}", status="Out", is_key=True) for i in range(12)]
    assert -6.0 <= _injury_adjustment(many) <= 0.0
    assert _injury_adjustment([]) == 0.0
