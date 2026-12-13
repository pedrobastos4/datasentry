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


def roc_auc_standard_error(auc: float, n_positive: int, n_negative: int) -> float:
    """Erro padrão do ROC-AUC pela fórmula de Hanley & McNeil (1982).

    Mostra quanto o AUC varia só pelo acaso da amostra: lotes com poucos
    positivos têm AUC muito instável.
    """
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    variance = (
        auc * (1 - auc) + (n_positive - 1) * (q1 - auc**2) + (n_negative - 1) * (q2 - auc**2)
    ) / (n_positive * n_negative)
    return float(np.sqrt(max(variance, 0.0)))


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
