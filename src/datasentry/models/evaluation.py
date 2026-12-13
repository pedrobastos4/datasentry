"""Métricas de classificação binária.

Fica separado do treino porque a Fase 3 (monitoramento de performance) usa as
mesmas funções nos lotes de produção que tiverem rótulos.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def classification_metrics(
    y_true: Any, y_proba: Any, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Calcula as métricas a partir das probabilidades da classe positiva.

    `roc_auc` fica como None quando só existe uma classe em `y_true` (a métrica
    não é definida nesse caso).
    """
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    roc_auc = (
        float(roc_auc_score(y_true_arr, y_proba_arr)) if len(np.unique(y_true_arr)) == 2 else None
    )
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
        "n_samples": int(len(y_true_arr)),
    }
