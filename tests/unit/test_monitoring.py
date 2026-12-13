"""Testes de prediction drift, performance, relatório e alertas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from datasentry.models.train import TrainingResult, train
from datasentry.monitoring.alerts import (
    AlertConfigError,
    evaluate_alerts,
    load_rules,
    parse_rules,
)
from datasentry.monitoring.performance import (
    NOT_VERIFIABLE_MESSAGE,
    STATUS_COMPUTED,
    STATUS_NOT_VERIFIABLE,
    evaluate_performance,
)
from datasentry.monitoring.prediction_drift import detect_prediction_drift
from datasentry.monitoring.report import monitor_batch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_METRICS = {"roc_auc": 0.80}


# ------------------------------------------------------------ prediction drift


def test_prediction_drift_detects_shift_in_probabilities() -> None:
    rng = np.random.default_rng(0)
    ref = rng.beta(2, 8, 5000)

    same = detect_prediction_drift(ref, rng.beta(2, 8, 1000))
    shifted = detect_prediction_drift(ref, rng.beta(5, 5, 1000))

    assert same.psi < 0.1
    assert shifted.psi > 0.25
    assert shifted.mean_current > shifted.mean_reference


def test_prediction_drift_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        detect_prediction_drift([], [0.1])


# ----------------------------------------------------------------- performance


def test_without_labels_degradation_is_not_verifiable() -> None:
    result = evaluate_performance([0.2, 0.7, 0.4], None, REFERENCE_METRICS)

    assert result.status == STATUS_NOT_VERIFIABLE
    assert result.message == NOT_VERIFIABLE_MESSAGE
    assert result.metrics is None
    assert result.roc_auc_drop is None


def test_all_missing_labels_is_also_not_verifiable() -> None:
    labels = pd.Series([np.nan, np.nan, np.nan])

    result = evaluate_performance([0.2, 0.7, 0.4], labels, REFERENCE_METRICS)

    assert result.status == STATUS_NOT_VERIFIABLE


def test_with_labels_computes_metrics_and_auc_drop() -> None:
    labels = pd.Series([0, 0, 1, 1])

    result = evaluate_performance([0.1, 0.6, 0.4, 0.9], labels, REFERENCE_METRICS)

    assert result.status == STATUS_COMPUTED
    assert result.metrics is not None
    assert result.metrics["roc_auc"] == pytest.approx(0.75)
    assert result.roc_auc_drop == pytest.approx(0.05)
    assert result.label_coverage == 1.0


def test_partial_labels_use_only_labeled_rows() -> None:
    labels = pd.Series([0, np.nan, 1, 1])

    result = evaluate_performance([0.1, 0.99, 0.4, 0.9], labels, REFERENCE_METRICS)

    assert result.metrics is not None
    assert result.metrics["n_samples"] == 3
    assert result.label_coverage == pytest.approx(0.75)
    assert "75%" in result.message


# ---------------------------------------------------------------------- alertas


def test_project_alert_file_is_valid() -> None:
    rules = load_rules(PROJECT_ROOT / "configs" / "alerts.yaml")

    assert {r.id for r in rules} == {
        "feature_psi",
        "drifted_feature_share",
        "prediction_psi",
        "roc_auc_drop",
    }
    assert all(r.rationale for r in rules)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({}, "rules"),
        ({"rules": [{"id": "x"}]}, "campos ausentes"),
        (
            {
                "rules": [
                    {"id": "x", "metric": "nope", "description": "d", "warning": 1, "critical": 2}
                ]
            },
            "não suportada",
        ),
        (
            {
                "rules": [
                    {
                        "id": "x",
                        "metric": "prediction_psi",
                        "description": "d",
                        "warning": 0.3,
                        "critical": 0.1,
                    }
                ]
            },
            "warning < critical",
        ),
    ],
)
def test_invalid_alert_config_gives_clear_error(config: dict[str, Any], message: str) -> None:
    with pytest.raises(AlertConfigError, match=message):
        parse_rules(config)


def test_severity_boundaries() -> None:
    rule = parse_rules(
        {
            "rules": [
                {
                    "id": "p",
                    "metric": "prediction_psi",
                    "description": "d",
                    "warning": 0.1,
                    "critical": 0.25,
                }
            ]
        }
    )[0]

    assert rule.severity_for(0.05) is None
    assert rule.severity_for(0.10) == "warning"
    assert rule.severity_for(0.25) == "critical"


# --------------------------------------------------- relatório de ponta a ponta


@pytest.fixture
def trained(bank_like: pd.DataFrame) -> TrainingResult:
    result = train(bank_like, seed=0, reference_end="2008-12")
    assert result.reference_sample is not None
    return result


def production_batch(bank_like: pd.DataFrame) -> pd.DataFrame:
    # Linhas de 2009 (as últimas 3 "meses" do conjunto sintético).
    return bank_like.iloc[-240:].copy()


def test_unlabeled_batch_has_no_performance_alert(
    trained: TrainingResult, bank_like: pd.DataFrame
) -> None:
    batch = production_batch(bank_like).drop(columns="y")
    rules = load_rules(PROJECT_ROOT / "configs" / "alerts.yaml")

    assert trained.reference_sample is not None
    report = monitor_batch(trained.model, trained.metadata, trained.reference_sample, batch)
    alerts = evaluate_alerts(report, rules)

    assert report.performance.status == STATUS_NOT_VERIFIABLE
    assert all(a.rule_id != "roc_auc_drop" for a in alerts)


def test_monitor_batch_keeps_missing_labels_as_unlabeled(
    trained: TrainingResult, bank_like: pd.DataFrame
) -> None:
    batch = production_batch(bank_like)
    batch.loc[batch.index[:60], "y"] = None  # 60 de 240 linhas sem rótulo

    assert trained.reference_sample is not None
    report = monitor_batch(trained.model, trained.metadata, trained.reference_sample, batch)

    assert report.performance.label_coverage == pytest.approx(0.75)
    assert report.performance.metrics is not None
    assert report.performance.metrics["n_samples"] == 180


def test_drifted_batch_raises_alerts_with_evidence(
    trained: TrainingResult, bank_like: pd.DataFrame
) -> None:
    batch = production_batch(bank_like)
    batch["age"] = batch["age"] + 40  # deslocamento enorme
    rules = load_rules(PROJECT_ROOT / "configs" / "alerts.yaml")

    assert trained.reference_sample is not None
    report = monitor_batch(trained.model, trained.metadata, trained.reference_sample, batch)
    alerts = evaluate_alerts(report, rules)

    assert "age" in report.drifted_features
    age_alerts = [a for a in alerts if a.evidence.get("feature") == "age"]
    assert age_alerts and age_alerts[0].severity == "critical"
    evidence = age_alerts[0].evidence
    for key in (
        "value",
        "warning_threshold",
        "critical_threshold",
        "p_value_adjusted",
        "n_current",
    ):
        assert key in evidence
    assert any(a.rule_id == "prediction_psi" for a in alerts)
    assert report.to_dict()["n_current"] == len(batch)


def _psi_rule(significance: dict[str, float] | None) -> dict[str, Any]:
    rule: dict[str, Any] = {
        "id": "p",
        "metric": "prediction_psi",
        "description": "d",
        "warning": 0.1,
        "critical": 0.25,
    }
    if significance is not None:
        rule["significance"] = significance
    return {"rules": [rule]}


def test_significance_raises_threshold_for_small_batches() -> None:
    rule = parse_rules(_psi_rule({"warning": 0.95, "critical": 0.99}))[0]

    # PSI 0,15: passa da faixa fixa (0,10), mas é normal num lote pequeno.
    assert rule.severity_for(0.15) == "warning"
    assert rule.severity_for(0.15, null_warning=0.19, null_critical=0.22) is None
    assert rule.severity_for(0.30, null_warning=0.19, null_critical=0.22) == "critical"


def test_significance_only_allowed_for_supported_metrics() -> None:
    config = {
        "rules": [
            {
                "id": "f",
                "metric": "feature_psi",
                "description": "d",
                "warning": 0.1,
                "critical": 0.25,
                "significance": {"warning": 0.95, "critical": 0.99},
            }
        ]
    }
    with pytest.raises(AlertConfigError, match="significance"):
        parse_rules(config)


def test_significance_values_must_be_probabilities() -> None:
    with pytest.raises(AlertConfigError, match="significance"):
        parse_rules(_psi_rule({"warning": 0.99, "critical": 0.95}))


def test_no_drift_small_batch_has_no_prediction_alert() -> None:
    rng = np.random.default_rng(1)
    ref = rng.beta(2, 8, 7000)
    rules = load_rules(PROJECT_ROOT / "configs" / "alerts.yaml")
    prediction_rule = next(r for r in rules if r.metric == "prediction_psi")
    false_alarms = 0
    for _ in range(200):
        drift = detect_prediction_drift(ref, rng.beta(2, 8, 100))
        null_w = drift.psi_null_quantile(0.95)
        null_c = drift.psi_null_quantile(0.99)
        false_alarms += prediction_rule.severity_for(drift.psi, null_w, null_c) is not None

    assert false_alarms / 200 <= 0.10
