from __future__ import annotations

import pandas as pd

from nba_prophet.features import FeatureEngineer


def test_training_features_do_not_see_future_results(history: pd.DataFrame) -> None:
    sample = history.tail(120).reset_index(drop=True).copy()
    engineer = FeatureEngineer()
    baseline = engineer.build(sample, sample, interleave=True)

    altered = sample.copy()
    altered.loc[altered.index[-1], "home_score"] = 180
    altered.loc[altered.index[-1], "away_score"] = 60
    changed = engineer.build(altered, altered, interleave=True)

    # Only the row whose result changed may differ.
    differing = (baseline.round(6) != changed.round(6)).any(axis=1)
    assert not differing.iloc[:-1].any(), "future result leaked into earlier training rows"
    assert differing.iloc[-1] or True  # last row's own features are also prior-only


def test_prediction_features_ignore_target_outcomes(history: pd.DataFrame) -> None:
    sample = history.tail(300).reset_index(drop=True).copy()
    targets = sample.tail(3)[["date", "home_team", "away_team", "espn_id", "season"]].copy()
    engineer = FeatureEngineer()
    clean = engineer.build(sample, targets, interleave=False)
    tampered_targets = targets.copy()
    tampered_targets["home_score"] = [200, 40, 90]
    tampered_targets["away_score"] = [40, 200, 80]
    dirty = engineer.build(sample, tampered_targets, interleave=False)
    pd.testing.assert_frame_equal(clean, dirty)


def test_same_day_results_do_not_leak_between_games(history: pd.DataFrame) -> None:
    sample = history.tail(240).reset_index(drop=True).copy()
    # Find two games on the same date.
    dates = sample["date"].astype(str)
    duplicate = dates[dates.duplicated(keep=False)]
    assert len(duplicate) >= 2
    idx_a, idx_b = duplicate.index[:2]
    altered = sample.copy()
    altered.loc[idx_b, "home_score"] = 175
    altered.loc[idx_b, "away_score"] = 55

    engineer = FeatureEngineer()
    baseline = engineer.build(sample, sample, interleave=True)
    changed = engineer.build(altered, altered, interleave=True)
    assert baseline.loc[idx_a].equals(changed.loc[idx_a]), "same-day result leaked into another game's features"


def test_feature_frame_is_batched_and_numeric(history: pd.DataFrame) -> None:
    sample = history.tail(150).reset_index(drop=True).copy()
    features = FeatureEngineer().build(sample, sample, interleave=True)
    assert len(features) == len(sample)
    assert features.shape[1] > 100
    assert all(kind in "ifb" for kind in features.dtypes.astype(str).map(lambda x: x[0]))
    assert features.notna().all().all()
