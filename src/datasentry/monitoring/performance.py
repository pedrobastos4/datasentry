"""Performance do modelo num lote: só é calculada quando há rótulos reais.

Regra do projeto: sem rótulos, o sistema **não afirma** que houve (ou não
houve) degradação. Drift de dados ou de previsão é um sinal de risco, não uma
medida de performance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from datasentry.models.evaluation import DEFAULT_THRESHOLD, classification_metrics

STATUS_COMPUTED = "computed"
STATUS_NOT_VERIFIABLE = "not_verifiable"
NOT_VERIFIABLE_MESSAGE = (
    "Degradação não verificável: o lote não tem rótulos reais. "
    "Drift de dados ou de previsão indica risco, mas não prova queda de performance."
)


@dataclass(frozen=True)
class PerformanceResult:
    status: str
    message: str
    metrics: dict[str, Any] | None
    reference_roc_auc: float | None
    roc_auc_drop: float | None
    label_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_performance(
    current_proba: Any,
    current_labels: pd.Series | None,
    reference_metrics: dict[str, Any],
    threshold: float = DEFAULT_THRESHOLD,
) -> PerformanceResult:
    """Calcula métricas nas linhas rotuladas do lote e a queda de ROC-AUC.

    `current_labels` pode ser None (lote sem rótulos) ou ter ausentes
    (rótulos parciais); só as linhas rotuladas entram nas métricas.
    """
    reference_auc = reference_metrics.get("roc_auc")
    proba = np.asarray(current_proba, dtype=float)

    if current_labels is None or current_labels.notna().sum() == 0:
        return PerformanceResult(
            status=STATUS_NOT_VERIFIABLE,
            message=NOT_VERIFIABLE_MESSAGE,
            metrics=None,
            reference_roc_auc=reference_auc,
            roc_auc_drop=None,
            label_coverage=0.0,
        )

    labeled = current_labels.notna().to_numpy()
    metrics = classification_metrics(
        current_labels[labeled].astype(int).to_numpy(), proba[labeled], threshold
    )
    current_auc = metrics["roc_auc"]
    drop = (
        float(reference_auc - current_auc)
        if reference_auc is not None and current_auc is not None
        else None
    )
    coverage = float(labeled.mean())
    message = "Métricas calculadas com rótulos reais."
    if coverage < 1:
        message += f" Só {coverage:.0%} das linhas têm rótulo."
    if current_auc is None:
        message += " ROC-AUC indefinido: o lote rotulado tem uma única classe."
    return PerformanceResult(
        status=STATUS_COMPUTED,
        message=message,
        metrics=metrics,
        reference_roc_auc=reference_auc,
        roc_auc_drop=drop,
        label_coverage=coverage,
    )
