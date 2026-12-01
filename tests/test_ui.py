"""Regression tests for user-facing prediction language and rating logic."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd

from nba_prophet.domain import Prediction
from nba_prophet.evaluation import star_rating
from nba_prophet.ui.app import _backtest_view, _order_picks
from nba_prophet.ui.components import (
    confidence_results_chart,
    game_card,
    ou_results_chart,
    prediction_explanation,
    total_comparison_chart,
)


def make_prediction(**overrides: object) -> Prediction:
    values = {
        "game_id": "g1",
        "date": date(2026, 11, 23),
        "home_team": "Boston Celtics",
        "away_team": "Denver Nuggets",
        "pred_home_score": 118.4,
        "pred_away_score": 110.2,
        "pred_total": 228.6,
        "pred_total_direct": 228.6,
        "pred_total_sum": 228.6,
        "pred_ht_home": 58.0,
        "pred_ht_away": 54.0,
        "pred_ht_total": 112.0,
        "home_win_prob": 0.64,
        "agreement": 0.82,
        "typical_error": 11.0,
        "over_line": 220.5,
        "game_time": "7:30 PM ET",
        "start_utc": datetime(2026, 11, 24, 0, 30, tzinfo=timezone.utc),
        "injury_notes": "BOS: Jayson Tatum Out",
        "model_version": "test-v1",
        "prediction_timestamp": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return Prediction(**values)  # type: ignore[arg-type]


def test_star_rating_is_not_inverted() -> None:
    assert star_rating(0.5) == 1, "a coin flip must not be rated five stars"
    assert star_rating(0.6) == 2
    assert star_rating(0.9) == 5
    assert star_rating(0.1) == 5, "a strong away favourite should also get five stars"
    assert star_rating(float("nan")) == 1


def test_star_rating_uses_observed_results_when_available() -> None:
    calibration = [{"range": "(0.5, 0.6]", "predicted": 0.55, "actual": 0.58, "count": 50}]
    assert star_rating(0.55, calibration) == 2  # observed 58% beats the raw 55% estimate
    assert star_rating(0.95, calibration) == 5


def test_line_edge_and_plain_strength() -> None:
    pick = make_prediction()
    assert pick.line_edge is not None and abs(pick.line_edge - 8.1) < 0.01
    assert pick.favorite == "Boston Celtics"
    assert pick.pick_strength == "Clear lean"
    assert make_prediction(home_win_prob=0.51).pick_strength == "Toss-up"
    assert make_prediction(over_line=None).line_edge is None


def test_card_shows_answers_confidence_and_halftime() -> None:
    card = game_card(make_prediction())

    assert "MAIN PICK · OVER / UNDER" in card
    assert "OVER 220.5" in card
    assert "PREDICTED TOTAL POINTS" in card
    assert "228.6" in card
    assert "PREDICTED WINNER" in card
    assert "Boston Celtics" in card
    assert "Home team" in card
    assert "INDIVIDUAL SCORE PREDICTIONS" in card
    assert "Denver Nuggets" in card
    assert "110.2" in card
    assert "118.4" in card
    assert "WIN PICK CONFIDENCE" in card
    assert "★★☆☆☆" in card
    assert "Slight" in card
    assert "1 star = toss-up" in card
    assert "FIRST HALF SCORE PREDICTIONS" in card
    assert "54.0" in card
    assert "58.0" in card
    assert "First-half total" in card
    assert "112.0" in card
    assert "SIGNAL CHECK" in card
    assert "ALIGNED" in card
    assert "Winner model is primary" in card
    assert "Modeled separately" in card
    assert "not a live halftime update" in card

    for hidden in (
        "Chance of winning", "Usually within", "Injury watch", "Models agree",
        "Saved earlier", "Clear lean", "How to read",
    ):
        assert hidden.lower() not in card.lower()


def test_card_stars_use_observed_calibration_when_available() -> None:
    calibration = [{"range": "(0.6, 0.7]", "predicted": 0.64, "actual": 0.9, "count": 50}]
    card = game_card(make_prediction(), calibration)

    assert "★★★★★" in card
    assert "Very strong" in card


def test_card_explains_missing_line_without_inventing_a_pick() -> None:
    card = game_card(make_prediction(over_line=None))
    assert "NO PICK" in card
    assert "No published total" in card
    assert "no over/under call" in card.lower()
    assert "220.5" not in card


def test_prediction_explanation_covers_score_winner_and_injuries() -> None:
    text = prediction_explanation(make_prediction())
    assert "Projected score" in text
    assert "118.4" in text and "110.2" in text
    assert "Projected total" in text and "228.6" in text
    assert "OVER 220.5" in text
    assert "Boston Celtics" in text and "64.0%" in text
    assert "Jayson Tatum Out" in text
    assert "not a validated betting edge" in text


def test_prediction_explanation_handles_missing_line() -> None:
    text = prediction_explanation(make_prediction(over_line=None))
    assert "Over/Under call:** none" in text
    assert "no pick is invented" in text


def test_sort_options_are_predictable() -> None:
    early = make_prediction(game_id="early", start_utc=datetime(2026, 11, 23, 20, 0, tzinfo=timezone.utc))
    late = make_prediction(game_id="late", start_utc=datetime(2026, 11, 24, 3, 0, tzinfo=timezone.utc))
    no_time = make_prediction(game_id="none", start_utc=None, game_time="TBD")
    assert [p.game_id for p in _order_picks([late, no_time, early], "Game time")] == ["early", "late", "none"]

    small = make_prediction(game_id="small", over_line=228.0)
    big = make_prediction(game_id="big", over_line=210.0)
    assert _order_picks([small, big, no_time], "Biggest difference from the line")[0].game_id == "big"

    close = make_prediction(game_id="close", home_win_prob=0.52)
    one_sided = make_prediction(game_id="one-sided", home_win_prob=0.9)
    assert _order_picks([one_sided, close], "Closest games")[0].game_id == "close"
    assert _order_picks([close, one_sided], "Most one-sided games")[0].game_id == "one-sided"


def test_backtest_view_compares_predictions_with_outcomes() -> None:
    frame = pd.DataFrame(
        [
            {
                "date": "2026-11-25",
                "away_team": "Detroit Pistons",
                "home_team": "Orlando Magic",
                "pred_home_score": 105.9,
                "pred_away_score": 104.2,
                "pred_total": 210.4,
                "line": 213.5,
                "over_under": "UNDER",
                "ou_correct": 1.0,
                "pred_winner": "Detroit Pistons",
                "home_win_prob": 0.40,
                "winner_correct": 1.0,
                "actual_home": 86.0,
                "actual_away": 104.0,
                "is_resolved": True,
            },
            {
                "date": "2026-11-24",
                "away_team": "Boston Celtics",
                "home_team": "Washington Wizards",
                "pred_home_score": 104.0,
                "pred_away_score": 112.9,
                "pred_total": 217.3,
                "line": 217.5,
                "over_under": "UNDER",
                "ou_correct": 0.0,
                "pred_winner": "Washington Wizards",
                "home_win_prob": 0.46,
                "winner_correct": 0.0,
                "actual_home": 116.0,
                "actual_away": 131.0,
                "is_resolved": True,
            },
            {
                "date": "2026-11-24",
                "away_team": "Dallas Mavericks",
                "home_team": "Denver Nuggets",
                "pred_total": 224.1,
                "is_resolved": False,
            },
        ]
    )

    view = _backtest_view(frame)

    assert len(view) == 2  # unresolved rows are hidden
    assert "actual_home" not in view.columns
    assert "winner_correct" not in view.columns
    first = view.iloc[0]
    assert first["Game"] == "Detroit Pistons at Orlando Magic"
    assert first["HOME v AWAY\nPRED"] == "105.9–104.2"
    assert first["HOME v AWAY\nACTUAL"] == "86–104"
    assert first["Total: predicted -> actual"] == "210.4 -> 190"
    assert first["Line pick"] == "UNDER 213.5"
    assert first["Line result"] == "✅ Correct"
    assert first["Winner: predicted -> actual"] == "Detroit Pistons -> Detroit Pistons"
    assert first["Win confidence"] == "★★☆☆☆ Slight"
    assert first["Winner result"] == "✅ Correct"
    second = view.iloc[1]
    assert second["HOME v AWAY\nPRED"] == "104.0–112.9"
    assert second["HOME v AWAY\nACTUAL"] == "116–131"
    assert second["Total: predicted -> actual"] == "217.3 -> 247"
    assert second["Line result"] == "❌ Wrong"
    assert second["Winner: predicted -> actual"] == "Washington Wizards -> Boston Celtics"
    assert second["Win confidence"] == "★☆☆☆☆ Toss-up"
    assert second["Winner result"] == "❌ Wrong"

    figure = confidence_results_chart(view)
    assert figure is not None
    assert [trace.name for trace in figure.data] == ["Correct", "Wrong"]
    assert sum(figure.data[0].y) == 1
    assert sum(figure.data[1].y) == 1

    ou_figure = ou_results_chart(view)
    assert ou_figure is not None
    assert [trace.name for trace in ou_figure.data] == ["Correct", "Wrong"]
    assert list(ou_figure.data[0].x) == ["OVER", "UNDER"]
    assert sum(ou_figure.data[0].y) == 1
    assert sum(ou_figure.data[1].y) == 1

    total_figure = total_comparison_chart(view)
    assert total_figure is not None
    assert [trace.name for trace in total_figure.data] == ["Predicted", "Actual"]
    assert list(total_figure.data[0].x) == [210.4, 217.3]
    assert list(total_figure.data[1].x) == [190, 247]
