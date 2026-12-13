"""Dashboard do DataSentry (Streamlit).

Rodar (com a API no ar), na pasta do projeto:

    python -m streamlit run src/datasentry/dashboard/app.py

O dashboard só fala com a API (DATASENTRY_API_URL), nunca com o banco.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from datasentry.dashboard import charts
from datasentry.dashboard.client import ApiClient, ApiError, ApiUnavailableError
from datasentry.dashboard.settings import DashboardSettings
from datasentry.dashboard.state import batch_from_query
from datasentry.dashboard.theme import SEVERITY_LABELS, Theme, theme_for

CACHE_SECONDS = 30


# --------------------------------------------------------------- utilidades


@st.cache_resource
def get_client(api_url: str) -> ApiClient:
    return ApiClient(api_url)


def client() -> ApiClient:
    return get_client(DashboardSettings().api_url)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def fetch(method: str, *args: Any, **kwargs: Any) -> Any:
    """Leituras da API com cache curto (o dashboard não martela a API a cada clique)."""
    return getattr(client(), method)(*args, **kwargs)


def refresh() -> None:
    fetch.clear()


def current_theme() -> Theme:
    return theme_for(st.context.theme.type)


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or value != value:  # None ou NaN
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def seen_at(timestamp: str | None) -> str:
    """Data em que o alerta foi marcado como visto, ou "—" se está pendente."""
    if timestamp is None:
        return "—"
    return pd.Timestamp(timestamp).strftime("%d/%m/%Y %H:%M")


def show_chart(figure: Any, table: pd.DataFrame, caption: str) -> None:
    """Gráfico + legenda explicativa + a mesma informação em tabela."""
    st.plotly_chart(figure, theme=None, use_container_width=True, config={"displaylogo": False})
    st.caption(caption)
    with st.expander("Ver como tabela"):
        st.dataframe(table, hide_index=True, use_container_width=True)


def selected_model() -> dict[str, Any] | None:
    models: list[dict[str, Any]] = st.session_state.get("models", [])
    model_id = st.session_state.get("model_id")
    return next((m for m in models if m["id"] == model_id), None)


# ------------------------------------------------------------------ sidebar


def sidebar() -> bool:
    """Mostra o estado da API e o seletor de modelo. Devolve False se a API caiu."""
    st.sidebar.title("DataSentry")
    try:
        health = fetch("health")
        models: list[dict[str, Any]] = fetch("list_models")
    except ApiUnavailableError as exc:
        st.sidebar.error("API fora do ar")
        st.error(
            "Não foi possível falar com a API. Confira se ela está rodando:\n\n"
            "`python -m uvicorn datasentry.api.main:app`"
        )
        st.caption(str(exc))
        if st.button("Tentar de novo"):
            refresh()
            st.rerun()
        return False

    if health.get("database") == "ok":
        st.sidebar.caption("✅ API e banco no ar")
    else:
        st.sidebar.warning("⚠️ API no ar, banco indisponível")

    st.session_state["models"] = models
    if not models:
        st.sidebar.info("Nenhum modelo registrado.")
        if st.sidebar.button("Registrar modelos treinados"):
            client().sync_models()
            refresh()
            st.rerun()
        return True

    labels = {m["id"]: f"{m['version']} · {m['algorithm']}" for m in models}
    st.sidebar.selectbox(
        "Modelo", options=list(labels), format_func=labels.__getitem__, key="model_id"
    )
    model = selected_model()
    if model:
        st.sidebar.caption(
            f"ROC-AUC de referência (teste): {fmt(model['reference_roc_auc'])}  \n"
            f"Referência até {model['reference_period_end']} · {len(model['features'])} features"
        )
    if st.sidebar.button("Atualizar dados"):
        refresh()
        st.rerun()
    return True


# ------------------------------------------------------------------ páginas


def overview_page() -> None:
    st.header("Visão geral")
    model = selected_model()
    if model is None:
        st.info("Registre um modelo na barra lateral para começar.")
        return
    batches: list[dict[str, Any]] = fetch("list_batches", model["id"])
    rules: list[dict[str, Any]] = fetch("list_alert_rules")
    pending: dict[str, int] = fetch("count_alerts", model_id=model["id"], acknowledged=False)
    theme = current_theme()
    frame = charts.timeline_frame(batches)

    if frame.empty:
        st.info("Nenhum lote enviado. Use a página **Enviar lote**.")
        return

    last = batches[-1]
    labeled = frame[frame["ROC-AUC"].notna()]
    n_critical = pending.get("critical", 0)
    cols = st.columns(4)
    cols[0].metric("Lotes monitorados", len(batches))
    cols[1].metric("Alertas critical pendentes", n_critical)
    cols[2].metric(
        f"Features com drift ({charts.batch_display_name(last)})",
        f"{last['report']['n_drifted_features']} de {last['report']['n_features']}",
    )
    if labeled.empty:
        cols[3].metric("Último ROC-AUC", "não verificável", help="Nenhum lote com rótulos.")
    else:
        row = labeled.iloc[-1]
        cols[3].metric(
            f"ROC-AUC ({row['lote']})",
            fmt(row["ROC-AUC"]),
            delta=fmt(-row["queda AUC"]) + " vs referência",
        )

    st.info(
        "**Drift não é degradação.** Drift mostra que os dados ou as previsões mudaram; "
        "só os rótulos reais dizem se o modelo piorou. Nos experimentos do projeto, o "
        "tamanho do drift não previu a queda de AUC (docs/experiments.md).",
        icon="ℹ️",
    )

    st.subheader("Prediction drift")
    show_chart(
        charts.prediction_psi_chart(frame, theme, charts.rule_thresholds(rules, "prediction_psi")),
        frame[["lote", "linhas", "PSI previsões", "prob. média"]],
        "PSI entre as probabilidades previstas no lote e na referência. As linhas tracejadas "
        "são os limites fixos; em lotes pequenos, o limite efetivo é maior (ajustado ao "
        "tamanho do lote para evitar falsos positivos).",
    )

    st.subheader("Data drift")
    show_chart(
        charts.drift_share_chart(
            frame, theme, charts.rule_thresholds(rules, "drifted_feature_share")
        ),
        frame[["lote", "linhas", "features com drift", "% features com drift"]],
        "Uma feature tem drift quando o teste é significativo após a correção de "
        "Benjamini-Hochberg e o tamanho do efeito passa do mínimo.",
    )

    st.subheader("Performance (só lotes com rótulos)")
    n_unlabeled = int((~frame["rótulos"]).sum())
    show_chart(
        charts.roc_auc_chart(frame, theme, model["reference_roc_auc"]),
        frame[["lote", "rótulos", "ROC-AUC", "queda AUC", "EP queda AUC"]],
        "Barras: ±1,96 erro padrão da queda de AUC (Hanley & McNeil). Quedas dentro da "
        "barra podem ser só acaso."
        + (
            f" {n_unlabeled} lote(s) sem rótulos ficam sem ponto: performance não verificável."
            if n_unlabeled
            else ""
        ),
    )


def batch_page() -> None:
    st.header("Lote")
    model = selected_model()
    if model is None:
        st.info("Registre um modelo na barra lateral para começar.")
        return
    batches: list[dict[str, Any]] = fetch("list_batches", model["id"])
    if not batches:
        st.info("Nenhum lote enviado ainda.")
        return
    options = {b["id"]: f"{charts.batch_display_name(b)} · {b['filename']}" for b in batches}
    # ?lote=<id> na URL abre um lote direto (link para compartilhar um relatório).
    raw = st.query_params.get("lote")
    chosen = batch_from_query(raw, st.session_state.get("lote_param"), options)
    if chosen is not None:
        st.session_state["batch_id"] = chosen
    st.session_state["lote_param"] = raw
    batch_id = st.selectbox(
        "Lote",
        options=list(reversed(list(options))),
        format_func=options.__getitem__,
        key="batch_id",
    )
    st.query_params["lote"] = str(batch_id)
    st.session_state["lote_param"] = str(batch_id)
    batch: dict[str, Any] = fetch("get_batch", batch_id)
    report: dict[str, Any] = fetch("get_report", batch_id)
    rules: list[dict[str, Any]] = fetch("list_alert_rules")

    for warning in batch["warnings"]:
        st.warning(warning, icon="⚠️")

    cols = st.columns(4)
    cols[0].metric("Linhas", batch["n_rows"])
    cols[1].metric(
        "Features com drift", f"{report['n_drifted_features']} de {report['n_features']}"
    )
    cols[2].metric("PSI das previsões", fmt(report["prediction_psi"]))
    cols[3].metric(
        "Prob. média prevista",
        fmt(report["mean_proba_current"]),
        delta=f"{fmt(report['mean_proba_current'] - report['mean_proba_reference'])} vs referência",
        delta_color="off",
    )

    st.subheader("Performance")
    performance = report["performance"]
    if report["performance_status"] == "not_verifiable":
        st.info(performance["message"], icon="🔒")
    else:
        metrics = performance["metrics"] or {}
        perf_cols = st.columns(4)
        perf_cols[0].metric(
            "ROC-AUC",
            fmt(metrics.get("roc_auc")),
            delta=None
            if report["roc_auc_drop"] is None
            else f"{fmt(-report['roc_auc_drop'])} vs referência",
        )
        perf_cols[1].metric("Erro padrão da queda", fmt(performance.get("roc_auc_drop_se")))
        perf_cols[2].metric("Recall", fmt(metrics.get("recall")))
        perf_cols[3].metric("Precisão", fmt(metrics.get("precision")))
        st.caption(performance["message"])

    st.subheader("Alertas")
    alerts_table(batch["alerts"])

    st.subheader("Drift por feature")
    feature_table = pd.DataFrame(report["features"])[
        [
            "feature",
            "drift_detected",
            "psi",
            "test",
            "p_value_adjusted",
            "effect_size_name",
            "effect_size",
            "missing_rate_reference",
            "missing_rate_current",
        ]
    ].sort_values("psi", ascending=False)
    show_chart(
        charts.feature_psi_chart(
            report["features"], current_theme(), charts.rule_thresholds(rules, "feature_psi")
        ),
        feature_table,
        "Pontos cheios: drift detectado (teste significativo após correção + efeito mínimo). "
        "Pontos vazios: sem drift, mesmo que o PSI passe da linha.",
    )

    with st.expander("Perfil do lote e checagem de schema"):
        st.json(batch["schema_check"], expanded=False)
        st.dataframe(
            pd.DataFrame(batch["profile"]["columns"])[
                ["name", "kind", "missing", "missing_rate", "n_unique"]
            ],
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("Apagar este lote"):
        st.write("Apaga o lote, o relatório e os alertas dele. Não dá para desfazer.")
        if st.checkbox("Confirmo que quero apagar", key=f"confirm_delete_{batch_id}") and st.button(
            "Apagar lote", type="primary"
        ):
            client().delete_batch(batch_id)
            refresh()
            st.rerun()


def alerts_table(alerts: list[dict[str, Any]]) -> None:
    if not alerts:
        st.success("Nenhum alerta neste lote.", icon="✅")
        return
    table = pd.DataFrame(
        {
            "severidade": [SEVERITY_LABELS.get(a["severity"], a["severity"]) for a in alerts],
            "regra": [a["rule_id"] for a in alerts],
            "mensagem": [a["message"] for a in alerts],
            "valor": [a["value"] for a in alerts],
            "limite usado": [a["evidence"].get(f"{a['severity']}_threshold") for a in alerts],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "valor": st.column_config.NumberColumn(format="%.3f"),
            "limite usado": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def upload_page() -> None:
    st.header("Enviar lote")
    model = selected_model()
    if model is None:
        st.info("Registre um modelo na barra lateral para começar.")
        return
    st.write(
        "CSV no formato do Bank Marketing (separador `;` ou `,`). A coluna `y` é opcional: "
        "sem ela, o relatório mede drift, mas não pode afirmar degradação."
    )
    with st.form("upload", clear_on_submit=True):
        file = st.file_uploader("Arquivo CSV", type=["csv"])
        label = st.text_input("Rótulo do lote (opcional)", max_chars=100, placeholder="2009-07")
        submitted = st.form_submit_button("Enviar e monitorar", type="primary")
    if not submitted:
        return
    if file is None:
        st.error("Escolha um arquivo CSV.")
        return
    try:
        with st.spinner("Validando e monitorando o lote..."):
            batch = client().upload_batch(model["id"], file.name, file.getvalue(), label or None)
    except ApiError as exc:
        st.error(exc.detail)
        for error in exc.errors:
            st.write(f"- {error}")
        return
    refresh()
    report = batch["report"]
    st.success(
        f"Lote {charts.batch_display_name(batch)} processado: {batch['n_rows']} linhas, "
        f"{report['n_drifted_features']} features com drift, "
        f"{sum(batch['alert_counts'].values())} alertas."
    )
    for warning in batch["warnings"]:
        st.warning(warning, icon="⚠️")
    st.session_state["batch_id"] = batch["id"]
    st.page_link(PAGES["batch"], label="Ver o relatório do lote", icon="➡️")


def alerts_page() -> None:
    st.header("Alertas")
    model = selected_model()
    if model is None:
        st.info("Registre um modelo na barra lateral para começar.")
        return
    cols = st.columns(2)
    severity = cols[0].selectbox("Severidade", ["todas", "critical", "warning"])
    status = cols[1].selectbox("Situação", ["pendentes", "todos"])
    alerts: list[dict[str, Any]] = fetch(
        "list_alerts",
        model_id=model["id"],
        severity=None if severity == "todas" else severity,
        acknowledged=False if status == "pendentes" else None,
    )
    if not alerts:
        st.success("Nenhum alerta com esses filtros.", icon="✅")
        return
    batches = {b["id"]: b for b in fetch("list_batches", model["id"])}
    table = pd.DataFrame(
        {
            "id": [a["id"] for a in alerts],
            "lote": [
                charts.batch_display_name(batches[a["batch_id"]])
                if a["batch_id"] in batches
                else a["batch_id"]
                for a in alerts
            ],
            "severidade": [SEVERITY_LABELS.get(a["severity"], a["severity"]) for a in alerts],
            "regra": [a["rule_id"] for a in alerts],
            "mensagem": [a["message"] for a in alerts],
            "visto em": [seen_at(a["acknowledged_at"]) for a in alerts],
        }
    )
    st.caption("Selecione linhas para marcar como vistas. O histórico não é apagado.")
    selection = st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="multi-row",
        # A chave muda depois de cada "marcar": a seleção antiga (por posição)
        # nunca aponta para outra linha da tabela atualizada.
        key=f"alerts_selection_{st.session_state.get('alerts_version', 0)}",
    )
    rows = selection.selection.rows
    if st.button(f"Marcar {len(rows)} como visto(s)", disabled=not rows):
        for row in rows:
            client().acknowledge_alert(int(table.iloc[row]["id"]))
        st.session_state["alerts_version"] = st.session_state.get("alerts_version", 0) + 1
        refresh()
        st.rerun()

    with st.expander("Como as severidades são definidas"):
        for rule in fetch("list_alert_rules"):
            st.markdown(
                f"**{rule['id']}** (warning ≥ {fmt(rule['warning'], 2)}, critical ≥ "
                f"{fmt(rule['critical'], 2)}): {rule['description']}  \n"
                f"_{rule['rationale'].strip()}_"
            )


# --------------------------------------------------------------------- main

PAGES = {
    "overview": st.Page(overview_page, title="Visão geral", icon="📈", default=True),
    "batch": st.Page(batch_page, title="Lote", icon="🔎", url_path="lote"),
    "upload": st.Page(upload_page, title="Enviar lote", icon="⬆️", url_path="enviar"),
    "alerts": st.Page(alerts_page, title="Alertas", icon="🚨", url_path="alertas"),
}


def main() -> None:
    st.set_page_config(page_title="DataSentry", page_icon="🛰️", layout="wide")
    navigation = st.navigation(list(PAGES.values()))
    try:
        if sidebar():
            navigation.run()
    except ApiError as exc:
        st.error(f"A API respondeu com erro: {exc.detail}")
        for error in exc.errors:
            st.write(f"- {error}")
    except ApiUnavailableError as exc:
        st.error(f"A API parou de responder: {exc}")


main()
