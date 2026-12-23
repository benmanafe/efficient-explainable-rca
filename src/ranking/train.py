from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import Config
from src.ranking.features import (
    build_feature_pipeline,
    get_categorical_columns,
    get_feature_columns,
    get_feature_names,
    get_numeric_columns,
    split_features_labels,
)
from src.utils.io_utils import ensure_dir


SUPPORTED_MODELS = ["logistic", "logistic_l1", "random_forest"]

_THRESHOLD_STEP = 0.01


class RankerTrainer:
    def __init__(
        self, config: Config, model_type: str = "random_forest",
        tune: bool = False, drop_zero_importance: bool = False,
    ):
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(f"Unknown model_type '{model_type}'. Choose from {SUPPORTED_MODELS}")
        self._config = config
        self._seed = config.ranking.random_seed
        self._cv_folds = config.ranking.cv_folds
        self._test_cloudbed = config.ranking.test_cloudbed
        self._model_type = model_type
        self._tune = tune and model_type == "random_forest"
        self._drop_zero_importance = drop_zero_importance
        self._zero_importance_features: list[str] = []

    @staticmethod
    def _build_model(model_type: str, seed: int) -> Any:
        if model_type == "logistic":
            return LogisticRegression(
                penalty="l2", C=1.0, solver="lbfgs",
                class_weight="balanced",
                max_iter=2000, random_state=seed, n_jobs=1,
            )
        elif model_type == "logistic_l1":
            return LogisticRegression(
                penalty="l1", C=0.1, solver="saga",
                class_weight="balanced",
                max_iter=5000, random_state=seed, n_jobs=1,
            )
        elif model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200, max_depth=10, min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed, n_jobs=-1,
            )
        raise ValueError(f"Unknown model_type: {model_type}")

    def _tune_hyperparams(self, X: np.ndarray, y: pd.Series) -> dict[str, Any]:
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [8, 12, 16, None],
            "min_samples_leaf": [2, 5, 10],
        }
        skf = StratifiedKFold(
            n_splits=min(5, self._cv_folds),
            shuffle=True, random_state=self._seed,
        )
        base_model = RandomForestClassifier(
            class_weight="balanced", random_state=self._seed, n_jobs=-1,
        )
        gs = GridSearchCV(
            base_model, param_grid,
            cv=skf, scoring="roc_auc",
            n_jobs=1, verbose=0,
        )
        gs.fit(X, y)
        logger = logging.getLogger(__name__)
        logger.info("Grid search best params: %s", gs.best_params_)
        logger.info("Grid search best CV ROC-AUC: %.4f", gs.best_score_)
        return gs.best_params_

    def train(
        self, df: pd.DataFrame,
    ) -> tuple[Any, "Pipeline", dict[str, Any]]:
        train_df = df[df["cloudbed"] != self._test_cloudbed].copy()
        test_df = df[df["cloudbed"] == self._test_cloudbed].copy()

        numeric_features = get_numeric_columns(train_df)
        categorical_features = get_categorical_columns(train_df)

        pipeline = build_feature_pipeline(numeric_features, categorical_features)
        X_train_full, y_train_full = split_features_labels(train_df)
        X_train_t = pipeline.fit_transform(X_train_full, y_train_full)

        feature_names = get_feature_names(
            pipeline, numeric_features, categorical_features
        )

        best_params: dict[str, Any] = {}
        if self._tune:
            best_params = self._tune_hyperparams(X_train_t, y_train_full)

        cv_metrics = self._run_cross_validation(X_train_t, y_train_full, self._model_type)

        model = self._build_model(self._model_type, self._seed)
        if self._model_type == "random_forest" and best_params:
            model.set_params(**best_params)
        model.fit(X_train_t, y_train_full)

        if not test_df.empty:
            X_test, y_test = split_features_labels(test_df)
            X_test_t = pipeline.transform(X_test)
            test_raw = self._evaluate(model, X_test_t, y_test)
            test_metrics = {f"test_{k}": v for k, v in test_raw.items()}
        else:
            test_metrics = {
                "test_accuracy": None,
                "test_precision": None,
                "test_recall": None,
                "test_f1": None,
                "test_roc_auc": None,
            }

        metrics = {
            **cv_metrics,
            **test_metrics,
            "model_type": self._model_type,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_features": len(feature_names),
            "positive_ratio_train": float(y_train_full.mean()),
            "feature_names": feature_names,
        }
        if best_params:
            metrics["best_params"] = best_params

        output_root = Path(self._config.paths.output_root)
        models_dir = output_root / "models"
        ensure_dir(models_dir)

        # Find optimal decision threshold from CV
        best_threshold = self._find_best_threshold(X_train_t, y_train_full, self._model_type)
        metrics["best_threshold"] = best_threshold

        # Re-run test evaluation with optimal threshold
        if not test_df.empty:
            X_test, y_test = split_features_labels(test_df)
            X_test_t = pipeline.transform(X_test)
            test_thresh = self._evaluate(model, X_test_t, y_test, threshold=best_threshold)
            test_metrics_t = {f"test_{k}_tuned": v for k, v in test_thresh.items()}
            metrics.update(test_metrics_t)

        # Save threshold for inference use
        threshold_path = models_dir / "decision_threshold.txt"
        with open(threshold_path, "w") as f:
            f.write(str(best_threshold))
        logger = logging.getLogger(__name__)
        logger.info("Optimal decision threshold: %.3f (saved to %s)", best_threshold, threshold_path)

        # Feature selection: drop zero-importance features and retrain
        if self._drop_zero_importance:
            self._identify_zero_importance_features(model, feature_names)
            if self._zero_importance_features:
                kept_features = [
                    f for f in feature_names
                    if f not in self._zero_importance_features
                ]
                logger = logging.getLogger(__name__)
                logger.info(
                    "Dropping %d zero-importance features, keeping %d",
                    len(self._zero_importance_features), len(kept_features),
                )

                reduced_df = self._filter_to_kept_features(df, kept_features)
                train_df_r = reduced_df[reduced_df["cloudbed"] != self._test_cloudbed].copy()
                test_df_r = reduced_df[reduced_df["cloudbed"] == self._test_cloudbed].copy()

                num_r = get_numeric_columns(train_df_r)
                cat_r = get_categorical_columns(train_df_r)
                pipeline_r = build_feature_pipeline(num_r, cat_r)
                X_train_r, y_train_r = split_features_labels(train_df_r)
                X_train_r_t = pipeline_r.fit_transform(X_train_r, y_train_r)
                feature_names_r = get_feature_names(pipeline_r, num_r, cat_r)

                cv_metrics_r = self._run_cross_validation(
                    X_train_r_t, y_train_r, self._model_type
                )

                model_r = self._build_model(self._model_type, self._seed)
                if self._model_type == "random_forest" and best_params:
                    model_r.set_params(**best_params)
                model_r.fit(X_train_r_t, y_train_r)

                if not test_df_r.empty:
                    X_test_r, y_test_r = split_features_labels(test_df_r)
                    X_test_r_t = pipeline_r.transform(X_test_r)
                    best_threshold_r = self._find_best_threshold(
                        X_train_r_t, y_train_r, self._model_type,
                    )
                    test_raw_r = self._evaluate(model_r, X_test_r_t, y_test_r)
                    test_metrics_r = {f"test_{k}": v for k, v in test_raw_r.items()}
                    test_tuned_r = self._evaluate(model_r, X_test_r_t, y_test_r,
                                                  threshold=best_threshold_r)
                    test_metrics_r.update({f"test_{k}_tuned": v for k, v in test_tuned_r.items()})
                    metrics["best_threshold"] = best_threshold_r
                    threshold_path = models_dir / "decision_threshold.txt"
                    with open(threshold_path, "w") as f:
                        f.write(str(best_threshold_r))
                else:
                    test_metrics_r = {
                        "test_accuracy": None, "test_precision": None,
                        "test_recall": None, "test_f1": None, "test_roc_auc": None,
                    }

                logger.info(
                    "Retrained with reduced features: CV ROC-AUC %.4f (was %.4f)",
                    cv_metrics_r.get("cv_roc_auc", 0),
                    cv_metrics.get("cv_roc_auc", 0),
                )

                model = model_r
                pipeline = pipeline_r
                feature_names = feature_names_r
                metrics = {
                    **cv_metrics_r,
                    **test_metrics_r,
                    "model_type": self._model_type,
                    "n_train": len(train_df_r),
                    "n_test": len(test_df_r),
                    "n_features": len(feature_names_r),
                    "positive_ratio_train": float(y_train_r.mean()),
                    "feature_names": feature_names_r,
                    "zero_importance_dropped": len(self._zero_importance_features),
                }
                if best_params:
                    metrics["best_params"] = best_params

        joblib.dump(model, str(models_dir / "evidence_ranker.joblib"))
        joblib.dump(pipeline, str(models_dir / "feature_scaler.joblib"))

        # Save SHAP explainer for tree-based models
        if hasattr(model, "feature_importances_"):
            try:
                explainer = shap.TreeExplainer(model)
                shap_path = models_dir / "shap_explainer.joblib"
                joblib.dump(explainer, str(shap_path))
                logging.getLogger(__name__).info("SHAP explainer saved to: %s", shap_path)
            except Exception as e:
                logging.getLogger(__name__).warning("Failed to save SHAP explainer: %s", e)

        self.save_feature_importance(
            model, feature_names,
            models_dir / "feature_importance.csv",
        )

        return model, pipeline, metrics

    @staticmethod
    def _find_best_threshold(
        X: np.ndarray, y: pd.Series, model_type: str, seed: int = 42,
    ) -> float:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        candidate_thresholds = np.arange(_THRESHOLD_STEP, 1.0, _THRESHOLD_STEP)
        fold_best: list[float] = []

        for train_idx, val_idx in skf.split(X, y):
            X_fold, X_val = X[train_idx], X[val_idx]
            y_fold, y_val = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = RankerTrainer._build_model(model_type, seed)
            fold_model.fit(X_fold, y_fold)

            try:
                val_probs = fold_model.predict_proba(X_val)[:, 1]
            except (AttributeError, IndexError):
                return 0.5

            best_f1 = 0.0
            best_t = 0.5
            for t in candidate_thresholds:
                preds = (val_probs >= t).astype(int)
                f1 = f1_score(y_val, preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = t
            fold_best.append(best_t)

        if not fold_best:
            return 0.5
        return round(float(np.mean(fold_best)), 4)

    def _run_cross_validation(
        self, X: np.ndarray, y: pd.Series, model_type: str,
    ) -> dict[str, Any]:
        if self._cv_folds < 2 or len(y) < self._cv_folds * 2:
            return {"cv_accuracy": None, "cv_precision": None,
                    "cv_recall": None, "cv_f1": None, "cv_roc_auc": None}

        skf = StratifiedKFold(
            n_splits=self._cv_folds,
            shuffle=True,
            random_state=self._seed,
        )
        accs, precs, recs, f1s, aucs = [], [], [], [], []

        for train_idx, val_idx in skf.split(X, y):
            X_fold, X_val = X[train_idx], X[val_idx]
            y_fold, y_val = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = self._build_model(model_type, self._seed)
            fold_model.fit(X_fold, y_fold)

            fold_metrics = self._evaluate(fold_model, X_val, y_val)
            if fold_metrics["accuracy"] is not None:
                accs.append(fold_metrics["accuracy"])
                precs.append(fold_metrics["precision"])
                recs.append(fold_metrics["recall"])
                f1s.append(fold_metrics["f1"])
                aucs.append(fold_metrics["roc_auc"])

        if not accs:
            return {"cv_accuracy": None}

        return {
            "cv_accuracy": round(float(np.mean(accs)), 4),
            "cv_accuracy_std": round(float(np.std(accs)), 4),
            "cv_precision": round(float(np.mean(precs)), 4),
            "cv_recall": round(float(np.mean(recs)), 4),
            "cv_f1": round(float(np.mean(f1s)), 4),
            "cv_roc_auc": round(float(np.mean(aucs)), 4),
        }

    @staticmethod
    def _evaluate(
        model: Any,
        X: np.ndarray,
        y: pd.Series,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        y_pred = model.predict(X)
        try:
            y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else y_pred
        except IndexError:
            y_prob = y_pred

        if threshold != 0.5:
            y_pred = (y_prob >= threshold).astype(int)

        unique = y.unique()
        has_both = len(unique) > 1

        return {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": (
                round(float(precision_score(y, y_pred, zero_division=0)), 4)
                if has_both else None
            ),
            "recall": (
                round(float(recall_score(y, y_pred, zero_division=0)), 4)
                if has_both else None
            ),
            "f1": (
                round(float(f1_score(y, y_pred, zero_division=0)), 4)
                if has_both else None
            ),
            "roc_auc": (
                round(float(roc_auc_score(y, y_prob)), 4)
                if has_both and len(set(y_prob)) > 1 else None
            ),
        }

    @staticmethod
    def save_feature_importance(
        model: Any,
        feature_names: list[str],
        path: str | Path,
    ) -> None:
        if hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(feature_names))
        sorted_idx = np.argsort(importances)[::-1]
        df = pd.DataFrame({
            "feature": [feature_names[i] for i in sorted_idx],
            "importance": importances[sorted_idx],
        })
        path = Path(path)
        ensure_dir(path.parent)
        df.to_csv(path, index=False)

    def _identify_zero_importance_features(
        self, model: Any, feature_names: list[str],
    ) -> None:
        if hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            self._zero_importance_features = []
            return
        self._zero_importance_features = [
            name for name, imp in zip(feature_names, importances)
            if imp == 0.0
        ]
        logger = logging.getLogger(__name__)
        logger.info(
            "Zero-importance features: %d / %d",
            len(self._zero_importance_features), len(feature_names),
        )

    @staticmethod
    def _filter_to_kept_features(
        df: pd.DataFrame, kept_features: list[str],
    ) -> pd.DataFrame:
        meta_cols = [
            "incident_id", "cloudbed", "node_id",
            "is_root_cause", "root_cause_reason",
        ]
        present_meta = [c for c in meta_cols if c in df.columns]
        present_kept = [c for c in kept_features if c in df.columns]
        return df[present_meta + present_kept].copy()
