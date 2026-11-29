"""Fast end-to-end training smoke test (synthetic data, reduced CV)."""

from __future__ import annotations

import pickle
import sys
import types
from dataclasses import replace
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from nba_prophet.config import SETTINGS
from nba_prophet.features import FeatureEngineer
from nba_prophet.modeling import (
    ModelBundle,
    ModelTrainer,
    TargetModels,
    _active_classes,
    _canonicalize,
    load_bundle,
    save_bundle,
)
from nba_prophet.teams import TEAMS


def synthetic_history(n: int = 480) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = date(2024, 10, 1)
    rows = []
    for i in range(n):
        home, away = rng.choice(TEAMS, size=2, replace=False)
        hs = int(np.clip(rng.normal(110, 12), 50, 180))
        as_ = int(np.clip(rng.normal(108, 12), 50, 180))
        row = {
            "date": (start + timedelta(days=i)).isoformat(),
            "home_team": home.name,
            "away_team": away.name,
            "home_score": hs,
            "away_score": as_,
            "total_score": hs + as_,
            "season": 2024,
            "espn_id": f"synthetic-{i}",
            "home_ht_score": hs // 2,
            "away_ht_score": as_ // 2,
        }
        for side in ("home", "away"):
            row[f"{side}_fg_pct"] = rng.uniform(35, 55)
            row[f"{side}_3p_pct"] = rng.uniform(20, 45)
            row[f"{side}_ft_pct"] = rng.uniform(60, 85)
            row[f"{side}_reb"] = rng.uniform(30, 60)
            row[f"{side}_ast"] = rng.uniform(15, 35)
            row[f"{side}_fga"] = rng.uniform(60, 100)
            row[f"{side}_fta"] = rng.uniform(15, 40)
            row[f"{side}_3pa"] = rng.uniform(15, 45)
            row[f"{side}_to"] = rng.uniform(8, 22)
        for quarter in range(1, 5):
            row[f"home_q{quarter}"] = hs / 4
            row[f"away_q{quarter}"] = as_ / 4
        rows.append(row)
    return pd.DataFrame(rows)


def test_training_and_persistence_smoke(tmp_path) -> None:
    settings = replace(SETTINGS, cv_folds=2, model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    history = synthetic_history()
    features = FeatureEngineer(settings).build(history, history, interleave=True)
    bundle = ModelTrainer(settings).train(history, features, progress=lambda _: None)

    assert bundle.version
    assert len(bundle.feature_columns) > 100
    assert bundle.metrics["total"]["n"] > 20
    assert 0.0 <= bundle.metrics["winner"]["accuracy"] <= 1.0
    assert bundle.metadata["feature_importance"]

    # Simulate Streamlit reloading modeling.py mid-training: the object keeps the
    # class name/module but a different class identity, which joblib rejects.
    class ReloadedBundle:
        pass

    ReloadedBundle.__module__ = "nba_prophet.modeling"
    ReloadedBundle.__name__ = "ModelBundle"
    ReloadedBundle.__qualname__ = "ModelBundle"
    stale = ReloadedBundle()
    stale.__dict__.update(bundle.__dict__)

    artifact = save_bundle(stale, settings)  # type: ignore[arg-type]
    assert artifact.exists()
    # Persisted artifacts are plain dicts, never dataclass instances whose
    # class identity can change when Streamlit reloads modeling.py.
    assert isinstance(joblib.load(artifact), dict)
    loaded = load_bundle(settings)
    assert isinstance(loaded, ModelBundle)
    assert loaded is not None
    assert loaded.version == bundle.version
    predicted = loaded.predict_features(features.head(3))
    assert set(["total", "home", "away", "pred_total", "home_win_prob", "agreement"]) <= set(predicted)
    assert np.isfinite(predicted["pred_total"]).all()


def test_active_classes_follow_reloaded_module(monkeypatch) -> None:
    module = types.ModuleType("nba_prophet.modeling")

    class LiveBundle:
        pass

    class LiveTargets:
        pass

    module.ModelBundle = LiveBundle  # type: ignore[attr-defined]
    module.TargetModels = LiveTargets  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nba_prophet.modeling", module)
    assert _active_classes() == (LiveBundle, LiveTargets)


def test_canonicalize_rebinds_stale_class(monkeypatch) -> None:
    module = types.ModuleType("nba_prophet._reload_probe")
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Live:
        pass

    class Stale:
        pass

    module.Live = Live  # type: ignore[attr-defined]
    Stale.__module__ = module.__name__
    Stale.__name__ = "Live"
    Stale.__qualname__ = "Live"
    stale = Stale()
    stale.value = 7  # type: ignore[attr-defined]

    rebuilt = _canonicalize({"nested": [stale]})
    assert type(rebuilt["nested"][0]) is Live
    assert rebuilt["nested"][0].value == 7


def test_save_bundle_retries_on_class_identity_error(tmp_path, monkeypatch) -> None:
    settings = replace(SETTINGS, model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    bundle = ModelBundle(
        version="identity-probe",
        feature_columns=["a"],
        scaler=StandardScaler(),
        targets={"total": TargetModels(bases={"ridge": Ridge()}, meta=Ridge(), direct_weight=0.5)},
        win_model=GradientBoostingClassifier(),
        win_calibrator=LogisticRegression(),
    )
    real_dump = joblib.dump
    attempts: list[int] = []

    def flaky_dump(obj, blob, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise pickle.PicklingError("it's not the same object as nba_prophet.modeling.ModelBundle")
        return real_dump(obj, blob, **kwargs)

    monkeypatch.setattr(joblib, "dump", flaky_dump)
    artifact = save_bundle(bundle, settings)
    assert len(attempts) == 2
    assert isinstance(joblib.load(artifact), dict)
    loaded = load_bundle(settings)
    assert loaded is not None
    assert loaded.version == "identity-probe"
