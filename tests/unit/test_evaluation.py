"""Testes das métricas de classificação."""

from __future__ import annotations

import pytest

from datasentry.models.evaluation import classification_metrics


def test_metrics_on_known_example() -> None:
    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.6, 0.4, 0.9]  # com limiar 0,5: previsões 0, 1, 0, 1

    m = classification_metrics(y_true, y_proba)

    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["n_samples"] == 4


def test_threshold_changes_predictions() -> None:
    m = classification_metrics([0, 1], [0.3, 0.4], threshold=0.35)

    assert m["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}


def test_roc_auc_is_none_with_single_class() -> None:
    m = classification_metrics([0, 0, 0], [0.2, 0.7, 0.1])

    assert m["roc_auc"] is None
    # Sem positivos previstos corretamente, precision/recall não podem dividir por zero.
    assert m["recall"] == 0.0
