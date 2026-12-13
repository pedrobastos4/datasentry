"""Testes das métricas de classificação."""

from __future__ import annotations

import numpy as np
import pytest

from datasentry.models.evaluation import classification_metrics, roc_auc_standard_error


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


def test_auc_standard_error_shrinks_with_more_samples() -> None:
    small = roc_auc_standard_error(0.7, n_positive=10, n_negative=90)
    large = roc_auc_standard_error(0.7, n_positive=1000, n_negative=9000)

    assert small > large > 0
    # Conta à mão (Hanley & McNeil), AUC=0,7, 10 positivos, 90 negativos:
    # Q1 = 0,7/1,3 = 0,53846; Q2 = 2*0,49/1,7 = 0,57647
    # var = (0,21 + 9*(Q1-0,49) + 89*(Q2-0,49)) / 900 = 0,0092689 -> EP = 0,09628
    assert small == pytest.approx(0.09628, abs=1e-4)


def test_auc_standard_error_is_nan_without_both_classes() -> None:
    assert np.isnan(roc_auc_standard_error(0.7, n_positive=0, n_negative=50))
