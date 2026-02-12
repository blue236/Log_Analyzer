from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class DetectorConfig:
    contamination: float = 0.02
    random_state: int = 42
    n_estimators: int = 300
    max_features_text: int = 5000


class LogAnomalyDetector:
    """Isolation-Forest-based anomaly detector for DLT-like log rows."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self.pipeline: Pipeline = self._build_pipeline()
        self._is_fitted = False
        self._score_threshold: float | None = None

    def _build_pipeline(self) -> Pipeline:
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "text",
                    TfidfVectorizer(ngram_range=(1, 2), max_features=self.config.max_features_text),
                    "message",
                ),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["ecu", "app", "context", "level"],
                ),
                ("numeric", StandardScaler(with_mean=False), ["level_num", "msg_len", "digit_ratio", "upper_ratio", "entropy"]),
            ],
            remainder="drop",
        )

        model = IsolationForest(
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            n_estimators=self.config.n_estimators,
            n_jobs=-1,
        )

        return Pipeline([("prep", preprocessor), ("iforest", model)])

    def fit(self, rows: Iterable[dict]) -> "LogAnomalyDetector":
        X = self._to_frame(rows)
        self.pipeline.fit(X)
        train_scores = self.pipeline.decision_function(X)
        q = self.config.contamination
        self._score_threshold = float(np.quantile(train_scores, q))
        self._is_fitted = True
        return self

    def decision_scores(self, rows: Iterable[dict]) -> np.ndarray:
        self._ensure_fitted()
        X = self._to_frame(rows)
        return self.pipeline.decision_function(X)

    def predict_raw(self, rows: Iterable[dict]) -> np.ndarray:
        self._ensure_fitted()
        scores = self.decision_scores(rows)
        threshold = self._score_threshold if self._score_threshold is not None else 0.0
        return np.where(scores < threshold, -1, 1)

    def predict_labels(self, rows: Iterable[dict]) -> list[str]:
        raw = self.predict_raw(rows)
        return ["abnormal" if r == -1 else "normal" for r in raw]

    def save(self, path: str) -> None:
        payload = {
            "config": self.config,
            "pipeline": self.pipeline,
            "fitted": self._is_fitted,
            "score_threshold": self._score_threshold,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str) -> "LogAnomalyDetector":
        payload = joblib.load(path)
        model = cls(config=payload["config"])
        model.pipeline = payload["pipeline"]
        model._is_fitted = payload.get("fitted", True)
        model._score_threshold = payload.get("score_threshold")
        return model

    @staticmethod
    def _to_frame(rows: Iterable[dict]) -> pd.DataFrame:
        df = pd.DataFrame(list(rows))
        if df.empty:
            raise ValueError("No rows provided.")
        return df

    def _ensure_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
