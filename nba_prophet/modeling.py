"""Training, honest evaluation, stacking, calibration and versioned persistence.

Every transformation fitted on data (scaler, meta-learner, calibrator) is fitted
on a strictly earlier time slice than the data it is evaluated on.
"""

from __future__ import annotations

import importlib
import io
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, GradientBoostingClassifier
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from .config import Settings, SETTINGS
from .logging_setup import get_logger
from .utils import atomic_write_bytes, atomic_write_json

log = get_logger("modeling")

TARGETS = ("total", "home", "away", "ht_home", "ht_away")


@dataclass
class TargetModels:
    bases: dict[str, Any]
    meta: Ridge
    direct_weight: float = 0.5


@dataclass
class ModelBundle:
    version: str
    feature_columns: list[str]
    scaler: StandardScaler
    targets: dict[str, TargetModels]
    win_model: GradientBoostingClassifier
    win_calibrator: LogisticRegression
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ prediction

    def predict_features(self, features: pd.DataFrame) -> dict[str, np.ndarray]:
        missing = [c for c in self.feature_columns if c not in features.columns]
        if missing:
            raise ValueError(f"Missing {len(missing)} features: {missing[:8]}")
        X = pd.DataFrame(
            self.scaler.transform(features[self.feature_columns].to_numpy(dtype=float)),
            columns=self.feature_columns,
        )
        result: dict[str, np.ndarray] = {}
        spreads: list[np.ndarray] = []
        for name, target in self.targets.items():
            predictions = np.column_stack([model.predict(X) for model in target.bases.values()])
            combined = target.meta.predict(predictions)
            result[name] = np.asarray(combined, dtype=float)
            if name == "total":
                spreads.append(np.std(predictions, axis=1))
        direct = result["total"]
        summed = result["home"] + result["away"]
        weight = self.targets["total"].direct_weight
        result["pred_total"] = weight * direct + (1.0 - weight) * summed
        result["pred_total_direct"] = direct
        result["pred_total_sum"] = summed
        result["pred_ht_total"] = result["ht_home"] + result["ht_away"]

        decision = self.win_model.decision_function(X)
        probs = self.win_calibrator.predict_proba(decision.reshape(-1, 1))[:, 1]
        result["home_win_prob"] = np.clip(probs, 0.02, 0.98)
        spread = spreads[0] if spreads else np.ones(len(X))
        # This measures how closely the base models agree, NOT the probability
        # that a prediction is correct. The UI labels it as agreement only.
        result["agreement"] = np.clip(1.0 - spread / 9.0, 0.05, 0.95)
        return result


class ModelTrainer:
    def __init__(self, settings: Settings = SETTINGS) -> None:
        self.settings = settings

    def train(
        self,
        history: pd.DataFrame,
        features: pd.DataFrame,
        progress: Callable[[str], None] | None = None,
    ) -> ModelBundle:
        if len(history) != len(features):
            raise ValueError("history and features must be row-aligned")
        if len(history) < 400:
            raise ValueError(f"Need at least 400 games to train, got {len(history)}")

        report = progress or (lambda _: None)
        frame = history.reset_index(drop=True).copy()
        frame["_date"] = pd.to_datetime(frame["date"])
        feature_frame = features.reset_index(drop=True)
        columns = [c for c in feature_frame.columns if feature_frame[c].dtype.kind in "ifb"]
        X = feature_frame[columns].to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Chronological split at date boundaries: no date may straddle two splits.
        unique_dates = np.sort(frame["_date"].unique())
        n_test = max(1, int(len(unique_dates) * self.settings.test_fraction))
        n_val = max(1, int(len(unique_dates) * self.settings.val_fraction))
        test_dates = set(unique_dates[-n_test:])
        val_dates = set(unique_dates[-n_test - n_val : -n_test])
        test_mask = frame["_date"].isin(test_dates).to_numpy()
        val_mask = frame["_date"].isin(val_dates).to_numpy()
        train_mask = ~test_mask & ~val_mask
        dev_mask = train_mask | val_mask
        if train_mask.sum() < 200 or test_mask.sum() < 30:
            raise ValueError("Insufficient games after chronological split")

        report(f"Splitting {train_mask.sum()} train / {val_mask.sum()} validation / {test_mask.sum()} test games")
        scaler = StandardScaler().fit(X[train_mask])
        Xs = pd.DataFrame(scaler.transform(X), columns=columns)

        score_sum = frame["home_score"] + frame["away_score"]
        verified_total = pd.to_numeric(frame["total_score"], errors="coerce").to_numpy(dtype=float)
        total_target = np.where(np.isfinite(verified_total), verified_total, score_sum.to_numpy(dtype=float))
        y: dict[str, np.ndarray] = {
            "total": total_target,
            "home": frame["home_score"].to_numpy(dtype=float),
            "away": frame["away_score"].to_numpy(dtype=float),
            "ht_home": pd.to_numeric(frame["home_ht_score"], errors="coerce").to_numpy(dtype=float),
            "ht_away": pd.to_numeric(frame["away_ht_score"], errors="coerce").to_numpy(dtype=float),
        }
        home_wins = (frame["home_score"] > frame["away_score"]).astype(int).to_numpy()

        bases = self._base_models()
        base_count = len(bases)
        plans: list[tuple[str, np.ndarray, np.ndarray]] = []
        for name in TARGETS:
            available = dev_mask & np.isfinite(y[name])
            if available.sum() < 200:
                available = np.isfinite(y[name])
            available_train = available & ~test_mask
            plans.append((name, available, available_train))
        total_fits = 2 + sum(
            self._fold_count(int(plan[2].sum())) * base_count + base_count for plan in plans
        )
        completed = 0

        def fit_done(detail: str) -> None:
            nonlocal completed
            completed += 1
            report(f"Training models {completed}/{total_fits} - {detail}")

        models: dict[str, TargetModels] = {}
        metrics: dict[str, Any] = {}
        for name, available, available_train in plans:
            report(f"Training {name} ensemble with out-of-fold stacking...")
            target_models, oof_mae = self._train_stacked(
                Xs,
                y[name],
                available_train,
                progress=lambda detail, target=name: fit_done(f"{target}: {detail}"),
                bases=bases,
            )
            # Decide direct-vs-summed blend from OOF quality, never from test data.
            if name == "total":
                home_pred = self._simple_baseline_predict(Xs, y["home"], available_train)
                away_pred = self._simple_baseline_predict(Xs, y["away"], available_train)
                sum_mae = float(np.mean(np.abs(y[name][available_train] - (home_pred + away_pred))))
                target_models.direct_weight = sum_mae / max(oof_mae + sum_mae, 1e-6)

            test_available = test_mask & np.isfinite(y[name])
            prediction = self._stacked_predict(target_models, Xs)[test_available]
            actual = y[name][test_available]
            baseline = float(np.mean(y[name][available_train]))
            metrics[name] = _regression_metrics(actual, prediction, baseline)
            models[name] = target_models

        report("Training and calibrating win classifier...")
        wc_train = train_mask
        wc_cal = val_mask
        win_model = GradientBoostingClassifier(
            n_estimators=220, learning_rate=0.04, max_depth=3, subsample=0.85,
            random_state=self.settings.random_seed,
        )
        win_model.fit(Xs.iloc[wc_train], home_wins[wc_train])
        fit_done("winner classifier")
        calibrator = LogisticRegression(C=1.0, max_iter=1000)
        cal_scores = win_model.decision_function(Xs.iloc[wc_cal]).reshape(-1, 1)
        calibrator.fit(cal_scores, home_wins[wc_cal])
        fit_done("probability calibration")
        cal_prob = calibrator.predict_proba(win_model.decision_function(Xs.iloc[test_mask]).reshape(-1, 1))[:, 1]
        metrics["winner"] = {
            "accuracy": float(np.mean((cal_prob >= 0.5).astype(int) == home_wins[test_mask])),
            "baseline_accuracy": float(max(np.mean(home_wins[train_mask]), 1 - np.mean(home_wins[train_mask]))),
            "log_loss": float(log_loss(home_wins[test_mask], cal_prob, labels=[0, 1])),
            "brier": float(brier_score_loss(home_wins[test_mask], cal_prob)),
        }
        metrics["ou"] = self._ou_metrics(frame, models, Xs, test_mask)
        metrics["splits"] = {
            "train": int(train_mask.sum()), "validation": int(val_mask.sum()), "test": int(test_mask.sum()),
            "train_start": str(frame.loc[train_mask, "date"].min()),
            "test_end": str(frame.loc[test_mask, "date"].max()),
        }

        version = datetime.now().strftime("%Y%m%d_%H%M%S")
        bundle = ModelBundle(
            version=version,
            feature_columns=columns,
            scaler=scaler,
            targets=models,
            win_model=win_model,
            win_calibrator=calibrator,
            metrics=metrics,
            metadata={
                "created_at": datetime.now(timezone.utc).isoformat(),
                "games": len(frame),
                "sklearn": sklearn.__version__,
                "targets": list(TARGETS),
                "method": "chronological split + time-series OOF stacking + time-ordered calibration",
            },
        )
        report("Computing permutation feature importance...")
        bundle.metadata["feature_importance"] = self._importance(bundle, Xs.iloc[test_mask], y["total"][test_mask])
        return bundle

    # ---------------------------------------------------------------- internals

    def _fold_count(self, rows: int) -> int:
        return min(self.settings.cv_folds, max(2, rows // 100))

    def _base_models(self) -> dict[str, Any]:
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        seed = self.settings.random_seed
        return {
            "xgb": XGBRegressor(
                n_estimators=350, max_depth=4, learning_rate=0.035, subsample=0.85,
                colsample_bytree=0.85, reg_lambda=2.0, min_child_weight=4,
                objective="reg:squarederror", tree_method="hist", n_jobs=4, random_state=seed,
            ),
            "lgb": LGBMRegressor(
                n_estimators=350, num_leaves=15, learning_rate=0.035, subsample=0.85,
                colsample_bytree=0.85, reg_lambda=2.0, n_jobs=4, random_state=seed, verbosity=-1,
            ),
            "rf": RandomForestRegressor(
                n_estimators=150, min_samples_leaf=6, max_features=0.7, n_jobs=4, random_state=seed,
            ),
            "hgb": HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                random_state=seed,
            ),
        }

    def _train_stacked(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        mask: np.ndarray,
        progress: Callable[[str], None] | None = None,
        bases: dict[str, Any] | None = None,
    ) -> tuple[TargetModels, float]:
        models = bases or self._base_models()
        Xi, yi = X.iloc[mask], y[mask]
        folds = TimeSeriesSplit(n_splits=self._fold_count(len(Xi)))
        n_folds = folds.get_n_splits()
        oof = np.full((len(Xi), len(models)), np.nan)
        for fold_no, (train_idx, val_idx) in enumerate(folds.split(Xi), 1):
            for slot, prototype in enumerate(models.values()):
                model = clone(prototype)
                model.fit(Xi.iloc[train_idx], yi[train_idx])
                oof[val_idx, slot] = model.predict(Xi.iloc[val_idx])
                if progress:
                    progress(f"fold {fold_no}/{n_folds} model {slot + 1}/{len(models)}")
        usable = np.isfinite(oof).all(axis=1)
        if usable.sum() < 50:
            raise ValueError("Not enough out-of-fold predictions for stacking")
        meta = Ridge(alpha=20.0).fit(oof[usable], yi[usable])
        oof_pred = meta.predict(oof[usable])
        oof_mae = float(np.mean(np.abs(yi[usable] - oof_pred)))

        final_bases = {name: clone(prototype) for name, prototype in models.items()}
        for index, model in enumerate(final_bases.values(), 1):
            model.fit(Xi, yi)
            if progress:
                progress(f"final fit {index}/{len(models)}")
        return TargetModels(bases=final_bases, meta=meta), oof_mae

    @staticmethod
    def _stacked_predict(models: TargetModels, X: pd.DataFrame) -> np.ndarray:
        matrix = np.column_stack([model.predict(X) for model in models.bases.values()])
        return np.asarray(models.meta.predict(matrix), dtype=float)

    @staticmethod
    def _simple_baseline_predict(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # Returns one prediction per *available* row, aligned with mask[mask].
        return np.full(int(mask.sum()), float(np.mean(y[mask])))

    @staticmethod
    def _ou_metrics(frame: pd.DataFrame, models: dict[str, TargetModels], X: pd.DataFrame, test_mask: np.ndarray) -> dict[str, Any]:
        if "over_line" in frame.columns:
            lines = pd.to_numeric(frame["over_line"], errors="coerce").to_numpy(dtype=float)
        else:
            lines = np.full(len(frame), np.nan)
        available = test_mask & np.isfinite(lines)
        if available.sum() < 20:
            return {"graded_games": int(available.sum()), "note": "No market lines in held-out data; O/U accuracy unavailable"}
        pred = ModelTrainer._stacked_predict(models["total"], X)[available]
        actual = (frame["home_score"] + frame["away_score"]).to_numpy(dtype=float)[available]
        line = lines[available]
        picks = np.where(pred > line, "OVER", "UNDER")
        correct = ((picks == "OVER") & (actual > line)) | ((picks == "UNDER") & (actual < line))
        push = actual == line
        result: dict[str, Any] = {
            "graded_games": int(available.sum()),
            "hit_rate": float(np.mean(correct[~push])) if (~push).any() else float("nan"),
            "push_rate": float(np.mean(push)),
        }
        over_prices = pd.to_numeric(frame.get("over_price"), errors="coerce").to_numpy(dtype=float) if "over_price" in frame.columns else np.full(len(frame), -110.0)
        under_prices = pd.to_numeric(frame.get("under_price"), errors="coerce").to_numpy(dtype=float) if "under_price" in frame.columns else np.full(len(frame), -110.0)
        profit = np.zeros(len(picks))
        for i, won in enumerate(correct):
            if push[i]:
                continue
            odds = over_prices[available][i] if picks[i] == "OVER" else under_prices[available][i]
            odds = -110.0 if not np.isfinite(odds) else odds
            if odds > 0:
                profit[i] = odds if won else -100.0
            else:
                profit[i] = (100.0 / abs(odds)) * 100.0 if won else -100.0
        result["roi_per_100"] = float(np.mean(profit))
        return result

    @staticmethod
    def _importance(bundle: ModelBundle, X: pd.DataFrame, y: np.ndarray) -> list[dict[str, Any]]:
        """Permutation importance computed directly, without sklearn estimator checks."""
        sample = min(400, len(X))
        rng = np.random.default_rng(0)
        indices = rng.choice(len(X), size=sample, replace=False)
        frame = X.iloc[indices].reset_index(drop=True)
        target = y[indices]

        def predict(values: pd.DataFrame) -> np.ndarray:
            return ModelTrainer._stacked_predict(bundle.targets["total"], values)

        try:
            baseline = predict(frame)
            base_mae = float(np.mean(np.abs(baseline - target)))
            rows: list[dict[str, Any]] = []
            for column in bundle.feature_columns:
                shuffled = frame.copy()
                shuffled[column] = frame[column].to_numpy()[rng.permutation(sample)]
                changed = predict(shuffled)
                rows.append(
                    {
                        "feature": column,
                        "importance": base_mae - float(np.mean(np.abs(changed - target))),
                    }
                )
            return sorted(rows, key=lambda item: item["importance"], reverse=True)[:25]
        except Exception as exc:  # importance is informational, never fatal
            log.warning("Feature importance unavailable: %s", exc)
            return []


# ------------------------------------------------------------------ persistence


def _active_classes() -> tuple[type, type]:
    """Resolve dataclasses from the module currently in sys.modules.

    Streamlit can keep an old copy of this module bound inside a cached service
    while a newer copy is importable. Pickling dataclass instances then fails
    with "not the same object". Serialising plain dicts and rebuilding with the
    active classes removes that identity trap entirely.
    """
    module = sys.modules.get("nba_prophet.modeling") or sys.modules.get(__name__)
    if module is not None and hasattr(module, "ModelBundle") and hasattr(module, "TargetModels"):
        return module.ModelBundle, module.TargetModels  # type: ignore[return-value]
    return ModelBundle, TargetModels


def _bundle_payload(bundle: Any) -> dict[str, Any]:
    """Flatten a bundle into plain containers before pickling."""
    return {
        "version": str(bundle.version),
        "feature_columns": list(bundle.feature_columns),
        "scaler": bundle.scaler,
        "targets": {
            str(name): {
                "bases": dict(models.bases),
                "meta": models.meta,
                "direct_weight": float(models.direct_weight),
            }
            for name, models in bundle.targets.items()
        },
        "win_model": bundle.win_model,
        "win_calibrator": bundle.win_calibrator,
        "metrics": dict(bundle.metrics),
        "metadata": dict(bundle.metadata),
    }


def _bundle_from_payload(payload: dict[str, Any]) -> Any:
    """Rebuild a bundle with the active ModelBundle/TargetModels classes."""
    bundle_cls, target_cls = _active_classes()
    targets = {
        str(name): target_cls(
            bases=dict(block["bases"]),
            meta=block["meta"],
            direct_weight=float(block.get("direct_weight", 0.5)),
        )
        for name, block in payload["targets"].items()
    }
    return bundle_cls(
        version=str(payload["version"]),
        feature_columns=list(payload["feature_columns"]),
        scaler=payload["scaler"],
        targets=targets,
        win_model=payload["win_model"],
        win_calibrator=payload["win_calibrator"],
        metrics=dict(payload.get("metrics") or {}),
        metadata=dict(payload.get("metadata") or {}),
    )


def _current_bundle(bundle: Any) -> Any:
    """Backward-compatible rebuild using the active module classes."""
    return _bundle_from_payload(_bundle_payload(bundle))


def _canonicalize(value: Any) -> Any:
    """Rebind objects whose class was replaced by a module reload.

    joblib refuses to pickle an instance when its class object is no longer the
    one bound in ``sys.modules``. Rebuilding the instance with the live class and
    copying its state makes even a stale estimator safe to serialize.
    """
    if isinstance(value, dict):
        return {key: _canonicalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonicalize(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_canonicalize(item) for item in value)
    cls = type(value)
    module_name = getattr(cls, "__module__", "") or ""
    if not module_name or module_name == "builtins":
        return value
    module = sys.modules.get(module_name) or importlib.import_module(module_name)
    current = getattr(module, getattr(cls, "__name__", ""), None)
    if current is not None and current is not cls:
        try:
            rebuilt = current.__new__(current)
            rebuilt.__dict__.update(getattr(value, "__dict__", {}))
            return rebuilt
        except Exception:  # leave unusual objects alone; never make save fatal
            return value
    return value


def save_bundle(bundle: Any, settings: Settings = SETTINGS) -> Path:
    settings.ensure_dirs()
    # Plain dicts pickle cleanly even when Streamlit reloaded modeling.py while
    # the service was training. No dataclass identity survives the disk write.
    payload = _bundle_payload(bundle)
    blob = io.BytesIO()
    try:
        joblib.dump(payload, blob, compress=3)
    except Exception as exc:
        # Last-resort guard: a Streamlit reload can leave estimator classes with
        # a stale identity too. Rebind every object to its live class and retry.
        if "not the same object" not in str(exc):
            raise
        log.warning("Stale class identity during save; rebinding objects and retrying: %s", exc)
        blob = io.BytesIO()
        payload = _canonicalize(payload)
        joblib.dump(payload, blob, compress=3)
    artifact = settings.model_dir / f"bundle_{payload['version']}.joblib"
    atomic_write_bytes(artifact, blob.getvalue())

    metadata = {
        "version": payload["version"],
        "metrics": payload["metrics"],
        **payload["metadata"],
        "feature_count": len(payload["feature_columns"]),
    }
    atomic_write_json(settings.model_dir / f"metadata_{payload['version']}.json", metadata)
    atomic_write_json(
        settings.model_dir / "latest.json",
        {"version": payload["version"], "created_at": datetime.now(timezone.utc).isoformat()},
    )

    versions = sorted(
        (p.name.removeprefix("bundle_").removesuffix(".joblib") for p in settings.model_dir.glob("bundle_*.joblib")),
        reverse=True,
    )
    for old in versions[settings.keep_model_versions :]:
        for pattern in (f"bundle_{old}.joblib", f"metadata_{old}.json"):
            (settings.model_dir / pattern).unlink(missing_ok=True)
    log.info("Saved model %s (%d features)", payload["version"], len(payload["feature_columns"]))
    return artifact


def load_bundle(settings: Settings = SETTINGS) -> ModelBundle | None:
    pointer = settings.model_dir / "latest.json"
    if not pointer.exists():
        return None
    try:
        version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
        artifact = settings.model_dir / f"bundle_{version}.joblib"
        raw = joblib.load(artifact)
        if isinstance(raw, dict):
            bundle = _bundle_from_payload(raw)
        else:
            # Legacy artifact from before the plain-dict format.
            bundle = _bundle_from_payload(_bundle_payload(raw))
    except (OSError, ValueError, KeyError, EOFError, TypeError, AttributeError) as exc:
        log.error("Could not load saved model: %s", exc)
        return None
    meta_path = settings.model_dir / f"metadata_{version}.json"
    if meta_path.exists():
        try:
            saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if saved_meta.get("sklearn") and saved_meta["sklearn"] != sklearn.__version__:
                log.warning("Model was trained with sklearn %s (running %s)", saved_meta["sklearn"], sklearn.__version__)
        except ValueError:
            pass
    log.info("Loaded model %s", bundle.version)
    return bundle


def _regression_metrics(actual: np.ndarray, prediction: np.ndarray, baseline: float) -> dict[str, float]:
    error = actual - prediction
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(1 - np.sum(error ** 2) / max(np.sum((actual - actual.mean()) ** 2), 1e-9)),
        "baseline_mae": float(np.mean(np.abs(actual - baseline))),
        "n": int(len(actual)),
    }
