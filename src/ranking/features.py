from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


META_COLUMNS = {"incident_id", "cloudbed", "node_id",
                "is_root_cause", "root_cause_reason"}

CATEGORICAL_COLUMNS = ["level_pod", "level_node", "level_service"]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in get_feature_columns(df)
        if c not in CATEGORICAL_COLUMNS
    ]


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in CATEGORICAL_COLUMNS if c in df.columns]


def split_features_labels(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    X = df[get_feature_columns(df)]
    y = df["is_root_cause"].astype(int)
    return X, y


def build_feature_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", StandardScaler(), numeric_features)
        )

    if categorical_features:
        from sklearn.preprocessing import OneHotEncoder
        transformers.append(
            ("categorical",
             OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical_features)
        )

    return Pipeline(steps=[
        ("preprocessor", ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )),
    ])


def get_feature_names(
    pipeline: Pipeline,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[str]:
    if not pipeline.named_steps.get("preprocessor"):
        return numeric_features

    transformer = pipeline.named_steps["preprocessor"]
    names: list[str] = []

    for name, _, cols in transformer.transformers_:
        if name == "numeric":
            names.extend(cols)
        elif name == "categorical" and hasattr(transformer, "named_transformers_"):
            ohe = transformer.named_transformers_.get("categorical")
            if ohe and hasattr(ohe, "get_feature_names_out"):
                names.extend(ohe.get_feature_names_out(cols).tolist())

    return names
