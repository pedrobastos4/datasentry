"""Gráficos do dashboard (Plotly), como funções puras: dados -> figura.

Ficam fora do app Streamlit para poderem ser testados sem abrir o navegador.
Especificações da skill dataviz: linha 2px, marcadores >= 8px com anel da cor
do fundo, grade fina e sólida, linhas de referência tracejadas com nome e
valor, um único eixo y, legenda só quando há 2+ séries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from datasentry.dashboard.theme import FONT_FAMILY, Theme

CHART_HEIGHT = 320
LOG_TICKS = [0.001, 0.01, 0.1, 1, 10, 100]
LINE_WIDTH = 2
MARKER_SIZE = 10
RING_WIDTH = 2
REFERENCE_DASH = "6px,4px"


# ------------------------------------------------------------------- dados


def batch_display_name(batch: dict[str, Any]) -> str:
    return str(batch.get("label") or f"lote {batch['id']}")


def timeline_frame(batches: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Uma linha por lote, em ordem de envio: a base dos gráficos e da tabela."""
    rows = []
    for batch in batches:
        report = batch.get("report") or {}
        counts = batch.get("alert_counts") or {}
        rows.append(
            {
                "lote": batch_display_name(batch),
                "id": batch["id"],
                "linhas": batch["n_rows"],
                "rótulos": batch["has_labels"],
                "features com drift": report.get("n_drifted_features"),
                "% features com drift": 100 * report.get("drifted_share", 0.0),
                "PSI previsões": report.get("prediction_psi"),
                "prob. média": report.get("mean_proba_current"),
                "ROC-AUC": report.get("roc_auc"),
                "queda AUC": report.get("roc_auc_drop"),
                "EP queda AUC": report.get("roc_auc_drop_se"),
                "critical": counts.get("critical", 0),
                "warning": counts.get("warning", 0),
            }
        )
    return pd.DataFrame(rows)


def rule_thresholds(rules: Sequence[dict[str, Any]], metric: str) -> tuple[float, float] | None:
    for rule in rules:
        if rule["metric"] == metric:
            return float(rule["warning"]), float(rule["critical"])
    return None


# ------------------------------------------------------------------ estilo


def _layout(fig: go.Figure, theme: Theme, *, height: int = CHART_HEIGHT) -> go.Figure:
    axis = {
        "showgrid": True,
        "gridcolor": theme.grid,
        "gridwidth": 1,
        "linecolor": theme.axis,
        "linewidth": 1,
        "zeroline": False,
        "automargin": True,
        "tickfont": {"color": theme.text_secondary},
        "title": {"font": {"color": theme.text_secondary}},
    }
    fig.update_layout(
        height=height,
        margin={"l": 64, "r": 16, "t": 28, "b": 48},
        paper_bgcolor=theme.surface,
        plot_bgcolor=theme.surface,
        font={"family": FONT_FAMILY, "color": theme.text_primary, "size": 13},
        separators=",.",  # decimal com vírgula
        hoverlabel={"font": {"family": FONT_FAMILY}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": theme.text_secondary},
        },
        showlegend=False,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_xaxes(showgrid=False)
    return fig


def _reference_line(
    fig: go.Figure,
    theme: Theme,
    value: float,
    name: str,
    *,
    horizontal: bool = True,
    log_axis: bool = False,
    value_text: str | None = None,
    above_marks: bool = False,
    label_left: bool = False,
) -> None:
    """Linha de limite: tracejada, cor de texto secundária, com nome e valor.

    Desenhada como shape + anotação (e não add_hline) porque, em eixo log, a
    anotação do Plotly usa log10 do valor e a linha usa o valor direto.
    """
    text = f"{name} {value_text or f'{value:.2f}'.replace('.', ',')}"
    position = math.log10(value) if log_axis else value
    line = {"color": theme.text_secondary, "width": 1.5, "dash": REFERENCE_DASH}
    font = {"color": theme.text_secondary, "size": 11}
    if horizontal:
        fig.add_shape(
            type="line",
            xref="paper",
            x0=0,
            x1=1,
            y0=value,
            y1=value,
            line=line,
            # Sobre as barras, sob as linhas de dados (skill dataviz).
            layer="above" if above_marks else "below",
        )
        fig.add_annotation(
            xref="paper",
            x=1,
            y=position,
            text=text,
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=font,
        )
    else:
        fig.add_shape(
            type="line", yref="paper", y0=0, y1=1, x0=value, x1=value, line=line, layer="below"
        )
        fig.add_annotation(
            yref="paper",
            y=1,
            x=position,
            text=text,
            showarrow=False,
            # Duas linhas próximas (0,10 e 0,25 no eixo log): uma legenda de
            # cada lado da sua linha, para os textos não se sobreporem.
            xanchor="right" if label_left else "left",
            yanchor="top",
            xshift=-4 if label_left else 4,
            font=font,
        )


def _log_ticks() -> dict[str, Any]:
    """Só as décadas no eixo log (sem a grade densa de 2, 3, 4...)."""
    return {
        "tickvals": LOG_TICKS,
        "ticktext": [f"{v:g}".replace(".", ",") for v in LOG_TICKS],
        "minor": {"showgrid": False},
    }


def _marker(theme: Theme, color: str, *, filled: bool = True) -> dict[str, Any]:
    if filled:
        return {
            "size": MARKER_SIZE,
            "color": color,
            "line": {"color": theme.surface, "width": RING_WIDTH},
        }
    return {"size": MARKER_SIZE, "color": theme.surface, "line": {"color": color, "width": 2}}


def _batch_axis(fig: go.Figure, frame: pd.DataFrame) -> None:
    """Eixo x com um lote por posição, na ordem de envio (os rótulos são texto livre)."""
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(frame["lote"]))


def _empty(theme: Theme, message: str) -> go.Figure:
    fig = _layout(go.Figure(), theme, height=160)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"color": theme.text_secondary},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    return fig


# ---------------------------------------------------------------- gráficos


def prediction_psi_chart(
    frame: pd.DataFrame, theme: Theme, thresholds: tuple[float, float] | None
) -> go.Figure:
    """PSI das previsões por lote (escala log: valores reais vão de 0,01 a 10)."""
    if frame.empty:
        return _empty(theme, "Nenhum lote enviado ainda.")
    fig = go.Figure(
        go.Scatter(
            x=frame["lote"],
            y=frame["PSI previsões"].clip(lower=1e-4),
            mode="lines+markers",
            line={"color": theme.accent, "width": LINE_WIDTH, "shape": "linear"},
            marker=_marker(theme, theme.accent),
            hovertemplate="<b>%{x}</b><br>PSI das previsões: %{y:.3f}<extra></extra>",
        )
    )
    _layout(fig, theme)
    _batch_axis(fig, frame)
    # PSI 0 (distribuição idêntica) não existe em eixo log: piso de 1e-4, como nas features.
    values = frame["PSI previsões"].dropna().clip(lower=1e-4)
    low = min(0.05, values.min() / 2) if not values.empty else 0.05
    high = max(1.0, values.max() * 2) if not values.empty else 1.0
    fig.update_yaxes(
        type="log",
        title_text="PSI (escala log)",
        range=[math.log10(low), math.log10(high)],
        **_log_ticks(),
    )
    if thresholds:
        _reference_line(fig, theme, thresholds[0], "warning (fixo)", log_axis=True)
        _reference_line(fig, theme, thresholds[1], "critical (fixo)", log_axis=True)
    return fig


def drift_share_chart(
    frame: pd.DataFrame, theme: Theme, thresholds: tuple[float, float] | None
) -> go.Figure:
    """% das features com drift por lote (colunas finas, um só tom)."""
    if frame.empty:
        return _empty(theme, "Nenhum lote enviado ainda.")
    fig = go.Figure(
        go.Bar(
            x=frame["lote"],
            y=frame["% features com drift"],
            marker={"color": theme.accent, "cornerradius": 4, "line": {"width": 0}},
            width=0.35,  # barras finas: a sobra da faixa vira respiro
            customdata=frame[["features com drift"]],
            hovertemplate=(
                "<b>%{x}</b><br>%{y:.0f}% das features com drift (%{customdata[0]})<extra></extra>"
            ),
        )
    )
    _layout(fig, theme)
    _batch_axis(fig, frame)
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="features com drift")
    if thresholds:
        for value, name in zip(thresholds, ("warning", "critical"), strict=True):
            _reference_line(
                fig, theme, 100 * value, name, value_text=f"{100 * value:.0f}%", above_marks=True
            )
    return fig


def roc_auc_chart(frame: pd.DataFrame, theme: Theme, reference_auc: float | None) -> go.Figure:
    """ROC-AUC dos lotes com rótulos, com barra de ±1,96 erro padrão da queda.

    Lotes sem rótulos ficam sem ponto (lacuna): não há como medir performance.
    """
    labeled = frame[frame["ROC-AUC"].notna()] if not frame.empty else frame
    if labeled.empty:
        return _empty(theme, "Nenhum lote com rótulos: performance não verificável.")
    half_width = 1.96 * frame["EP queda AUC"].fillna(0)
    fig = go.Figure(
        go.Scatter(
            x=frame["lote"],
            y=frame["ROC-AUC"],
            mode="lines+markers",
            connectgaps=False,
            line={"color": theme.accent, "width": LINE_WIDTH},
            marker=_marker(theme, theme.accent),
            error_y={
                "type": "data",
                "array": half_width,
                "color": theme.accent,
                "thickness": 1.5,
                "width": 4,
            },
            customdata=frame[["queda AUC", "EP queda AUC"]],
            hovertemplate=(
                "<b>%{x}</b><br>ROC-AUC: %{y:.3f}<br>queda: %{customdata[0]:.3f}"
                " (EP %{customdata[1]:.3f})<extra></extra>"
            ),
        )
    )
    _layout(fig, theme)
    fig.update_yaxes(title_text="ROC-AUC", range=[0.4, 1.0])
    # Todos os lotes no eixo x, inclusive os sem rótulo (a lacuna fica visível).
    _batch_axis(fig, frame)
    if reference_auc is not None:
        _reference_line(
            fig,
            theme,
            reference_auc,
            "referência",
            value_text=f"{reference_auc:.3f}".replace(".", ","),
        )
    return fig


def feature_psi_chart(
    features: Sequence[dict[str, Any]],
    theme: Theme,
    thresholds: tuple[float, float] | None,
) -> go.Figure:
    """PSI por feature, ordenado. Destaque: features com drift (teste + efeito).

    Pontos em escala log (não barras: barra precisa começar no zero). A cor e o
    preenchimento dizem se houve drift, então a informação não depende só da cor.
    """
    if not features:
        return _empty(theme, "Relatório sem features.")
    frame = pd.DataFrame(features).sort_values("psi", ascending=True)
    frame["psi_plot"] = frame["psi"].clip(lower=1e-4)
    fig = go.Figure()
    for drifted, name, color in (
        (False, "sem drift", theme.context),
        (True, "com drift", theme.accent),
    ):
        part = frame[frame["drift_detected"] == drifted]
        fig.add_trace(
            go.Scatter(
                x=part["psi_plot"],
                y=part["feature"],
                mode="markers",
                name=name,
                marker=_marker(theme, color, filled=drifted),
                customdata=part[["test", "p_value_adjusted", "effect_size_name", "effect_size"]],
                hovertemplate=(
                    "<b>%{y}</b><br>PSI: %{x:.3f}<br>teste %{customdata[0]}, "
                    "p ajustado %{customdata[1]:.2g}<br>%{customdata[2]}: "
                    "%{customdata[3]:.3f}<extra>" + name + "</extra>"
                ),
            )
        )
    _layout(fig, theme, height=max(CHART_HEIGHT, 28 * len(frame) + 60))
    fig.update_layout(showlegend=True)
    fig.update_xaxes(type="log", title_text="PSI (escala log)", showgrid=True, **_log_ticks())
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=list(frame["feature"]))
    if thresholds:
        _reference_line(
            fig, theme, thresholds[0], "warning", horizontal=False, log_axis=True, label_left=True
        )
        _reference_line(fig, theme, thresholds[1], "critical", horizontal=False, log_axis=True)
    return fig
