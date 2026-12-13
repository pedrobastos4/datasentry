"""Testes dos gráficos do dashboard (dados -> figura), sem navegador."""

from __future__ import annotations

from typing import Any

import pytest

from datasentry.dashboard import charts
from datasentry.dashboard.theme import DARK, LIGHT, theme_for

RULES = [
    {"metric": "prediction_psi", "warning": 0.1, "critical": 0.25},
    {"metric": "drifted_feature_share", "warning": 0.2, "critical": 0.5},
]


def batch(batch_id: int, label: str | None, *, labeled: bool = True) -> dict[str, Any]:
    return {
        "id": batch_id,
        "label": label,
        "n_rows": 200,
        "has_labels": labeled,
        "alert_counts": {"critical": 2},
        "report": {
            "n_drifted_features": 9,
            "n_features": 18,
            "drifted_share": 0.5,
            "prediction_psi": 4.0,
            "mean_proba_current": 0.6,
            "roc_auc": 0.6 if labeled else None,
            "roc_auc_drop": 0.07 if labeled else None,
            "roc_auc_drop_se": 0.04 if labeled else None,
        },
    }


BATCHES = [batch(1, "2009-07"), batch(2, None), batch(3, "2010-08", labeled=False)]


def test_timeline_frame_has_one_row_per_batch_in_order() -> None:
    frame = charts.timeline_frame(BATCHES)

    assert list(frame["lote"]) == ["2009-07", "lote 2", "2010-08"]
    assert list(frame["% features com drift"]) == [50.0, 50.0, 50.0]
    assert frame["ROC-AUC"].isna().tolist() == [False, False, True]
    assert list(frame["critical"]) == [2, 2, 2]


def test_rule_thresholds() -> None:
    assert charts.rule_thresholds(RULES, "prediction_psi") == (0.1, 0.25)
    assert charts.rule_thresholds(RULES, "roc_auc_drop") is None


def test_prediction_chart_uses_log_axis_and_named_reference_lines() -> None:
    frame = charts.timeline_frame(BATCHES)

    fig = charts.prediction_psi_chart(frame, LIGHT, (0.1, 0.25))

    assert fig.layout.yaxis.type == "log"
    assert fig.layout.xaxis.type == "category"
    assert len(fig.layout.shapes) == 2
    texts = [a.text for a in fig.layout.annotations]
    assert texts == ["warning (fixo) 0,10", "critical (fixo) 0,25"]
    # Em eixo log, a anotação fica em log10(valor), na mesma altura da linha.
    assert fig.layout.annotations[0].y == pytest.approx(-1.0)
    assert fig.data[0].line.color == LIGHT.accent


def test_drift_share_chart_puts_limits_above_bars() -> None:
    fig = charts.drift_share_chart(charts.timeline_frame(BATCHES), DARK, (0.2, 0.5))

    assert [a.text for a in fig.layout.annotations] == ["warning 20%", "critical 50%"]
    assert all(s.layer == "above" for s in fig.layout.shapes)
    assert fig.data[0].marker.color == DARK.accent


def test_auc_chart_leaves_gap_for_unlabeled_batches() -> None:
    frame = charts.timeline_frame(BATCHES)

    fig = charts.roc_auc_chart(frame, LIGHT, reference_auc=0.671)

    assert list(fig.layout.xaxis.categoryarray) == ["2009-07", "lote 2", "2010-08"]
    assert fig.data[0].y[2] is None or fig.data[0].y[2] != fig.data[0].y[2]  # None ou NaN
    assert fig.data[0].error_y.array[0] == pytest.approx(1.96 * 0.04)
    assert fig.layout.annotations[0].text == "referência 0,671"


def test_auc_chart_without_labels_says_not_verifiable() -> None:
    frame = charts.timeline_frame([batch(1, "a", labeled=False)])

    fig = charts.roc_auc_chart(frame, LIGHT, 0.67)

    assert "não verificável" in fig.layout.annotations[0].text


def test_empty_timeline_shows_message() -> None:
    frame = charts.timeline_frame([])

    for fig in (
        charts.prediction_psi_chart(frame, LIGHT, None),
        charts.drift_share_chart(frame, LIGHT, None),
    ):
        assert "Nenhum lote" in fig.layout.annotations[0].text


def test_feature_chart_separates_drifted_features_by_fill_not_only_color() -> None:
    features = [
        {
            "feature": "age",
            "psi": 0.5,
            "drift_detected": True,
            "test": "ks",
            "p_value_adjusted": 0.001,
            "effect_size_name": "w",
            "effect_size": 0.3,
        },
        {
            "feature": "job",
            "psi": 0.0,
            "drift_detected": False,
            "test": "chi2",
            "p_value_adjusted": 0.9,
            "effect_size_name": "v",
            "effect_size": 0.01,
        },
    ]

    fig = charts.feature_psi_chart(features, LIGHT, (0.1, 0.25))

    no_drift, drift = fig.data
    assert (no_drift.name, drift.name) == ("sem drift", "com drift")
    assert drift.marker.color == LIGHT.accent
    assert no_drift.marker.color == LIGHT.surface  # vazio: só o contorno
    assert no_drift.marker.line.color == LIGHT.context
    assert no_drift.x[0] == pytest.approx(1e-4)  # PSI 0 não quebra o eixo log
    assert fig.layout.showlegend


def test_theme_for() -> None:
    assert theme_for("dark") is DARK
    assert theme_for("light") is LIGHT
    assert theme_for(None) is LIGHT


def test_prediction_chart_handles_psi_zero_on_log_axis() -> None:
    zero = batch(1, "igual")
    zero["report"]["prediction_psi"] = 0.0

    fig = charts.prediction_psi_chart(charts.timeline_frame([zero]), LIGHT, (0.1, 0.25))

    assert fig.data[0].y[0] == pytest.approx(1e-4)
    assert fig.layout.yaxis.range[0] <= -4
