"""Junta data drift, prediction drift e performance num relatório por lote."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from datasentry.data.bank import NEGATIVE_LABEL, POSITIVE_LABEL, TARGET_COLUMN, prepare_inputs
from datasentry.models.persistence import REFERENCE_PROBA_COLUMN
from datasentry.monitoring.drift import DriftConfig, FeatureDrift, detect_data_drift
from datasentry.monitoring.performance import PerformanceResult, evaluate_performance
from datasentry.monitoring.prediction_drift import PredictionDrift, detect_prediction_drift


@dataclass(frozen=True)
class MonitoringReport:
    features: list[FeatureDrift]
    prediction: PredictionDrift
    performance: PerformanceResult
    n_current: int

    @property
    def drifted_features(self) -> list[str]:
        return [f.feature for f in self.features if f.drift_detected]

    @property
    def drifted_share(self) -> float:
        return len(self.drifted_features) / len(self.features) if self.features else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_current": self.n_current,
            "drifted_features": self.drifted_features,
            "drifted_share": self.drifted_share,
            "features": [f.to_dict() for f in self.features],
            "prediction": self.prediction.to_dict(),
            "performance": self.performance.to_dict(),
        }


def build_report(
    reference_x: pd.DataFrame,
    current_x: pd.DataFrame,
    reference_proba: Any,
    current_proba: Any,
    reference_metrics: dict[str, Any],
    current_labels: pd.Series | None = None,
    *,
    config: DriftConfig | None = None,
    threshold: float = 0.5,
) -> MonitoringReport:
    return MonitoringReport(
        features=detect_data_drift(reference_x, current_x[reference_x.columns], config),
        prediction=detect_prediction_drift(reference_proba, current_proba),
        performance=evaluate_performance(
            current_proba, current_labels, reference_metrics, threshold
        ),
        n_current=len(current_x),
    )


def monitor_batch(
    model: Pipeline,
    metadata: dict[str, Any],
    reference_sample: pd.DataFrame,
    batch: pd.DataFrame,
    *,
    has_labels: bool = True,
    config: DriftConfig | None = None,
) -> MonitoringReport:
    """Monitora um lote no formato do CSV original (com ou sem a coluna `y`).

    A referência é a amostra salva no treino (conjunto de teste com as
    probabilidades previstas fora da amostra).
    """
    features = metadata["features"]
    labels: pd.Series | None = None
    if has_labels and TARGET_COLUMN in batch.columns:
        # Rótulo vazio continua NaN (rótulos parciais): só as linhas rotuladas
        # entram nas métricas. `prepare_features` transformaria vazio em 0.
        labels = batch[TARGET_COLUMN].map({POSITIVE_LABEL: 1, NEGATIVE_LABEL: 0})
    current_x = prepare_inputs(batch)[features]
    current_proba = model.predict_proba(current_x)[:, 1]

    reference_x = reference_sample[features]
    return build_report(
        reference_x,
        current_x,
        reference_sample[REFERENCE_PROBA_COLUMN].to_numpy(),
        current_proba,
        metadata["test_metrics"],
        labels,
        config=config,
        threshold=float(metadata.get("threshold", 0.5)),
    )
