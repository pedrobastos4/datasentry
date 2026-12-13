"""Regras de negócio da API: registrar modelos e processar lotes.

As rotas (routes/) só cuidam de HTTP; tudo o que acessa o banco ou roda o
monitoramento fica aqui, e pode ser testado sem subir o servidor.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from datasentry.api.serialization import finite_or_none, to_jsonable
from datasentry.data.validation import (
    UploadValidationError,
    coerce_to_schema,
    compare_schema,
    expected_schema,
    profile_dataframe,
    read_csv_upload,
)
from datasentry.db.models import (
    AlertRecord,
    Batch,
    FeatureDriftRecord,
    ModelVersion,
    Report,
    utc_now,
)
from datasentry.models.persistence import (
    MODEL_FILENAME,
    REFERENCE_FILENAME,
    load_model,
    load_reference_sample,
)
from datasentry.monitoring.alerts import AlertRule, evaluate_alerts, load_rules
from datasentry.monitoring.report import MonitoringReport, monitor_batch

logger = logging.getLogger(__name__)

# Abaixo disso os testes de drift quase não têm poder, e o PSI fica instável.
MIN_BATCH_ROWS = 30
# Nos experimentos (docs/experiments.md), lotes menores que isso têm limites
# estatísticos bem mais altos: só mudanças grandes são detectadas.
SMALL_BATCH_ROWS = 500


class NotFoundError(LookupError):
    """Registro não encontrado (a API responde 404)."""


# ------------------------------------------------------------------ modelos


@lru_cache(maxsize=4)
def load_artifacts(directory: str) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Carrega modelo, metadados e amostra de referência (uma vez por pasta)."""
    model, metadata = load_model(Path(directory))
    return model, metadata, load_reference_sample(Path(directory))


@lru_cache(maxsize=4)
def cached_rules(path: str) -> list[AlertRule]:
    return load_rules(Path(path))


def register_model(session: Session, directory: Path) -> ModelVersion:
    """Registra a pasta de um modelo treinado. Se já existe, devolve o registro."""
    version = directory.name
    existing = session.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if existing is not None:
        return existing
    _, metadata, _ = load_artifacts(directory.as_posix())
    record = ModelVersion(
        version=version,
        algorithm=str(metadata.get("model_name", "unknown")),
        artifacts_path=directory.as_posix(),
        reference_roc_auc=finite_or_none(metadata.get("test_metrics", {}).get("roc_auc")),
        reference_period_end=metadata.get("reference_period", {}).get("end"),
        model_metadata=to_jsonable(metadata),
    )
    session.add(record)
    session.flush()
    return record


def sync_models(session: Session, artifacts_dir: Path) -> list[ModelVersion]:
    """Registra todas as pastas de modelo em `artifacts_dir` que ainda não estão no banco."""
    if not artifacts_dir.is_dir():
        return []
    directories = sorted(p for p in artifacts_dir.iterdir() if (p / MODEL_FILENAME).exists())
    records = []
    for directory in directories:
        # Sem a amostra de referência não há com o que comparar os lotes.
        if not (directory / REFERENCE_FILENAME).exists():
            logger.warning("Modelo %s ignorado: falta %s", directory.name, REFERENCE_FILENAME)
            continue
        records.append(register_model(session, directory))
    session.commit()
    return records


def list_models(session: Session) -> list[ModelVersion]:
    query = select(ModelVersion).order_by(ModelVersion.registered_at.desc(), ModelVersion.id.desc())
    return list(session.scalars(query))


def get_model(session: Session, model_id: int) -> ModelVersion:
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise NotFoundError(f"Modelo {model_id} não encontrado.")
    return model


# ------------------------------------------------------------------- lotes


def batch_warnings(n_rows: int, extra_columns: list[str], has_labels: bool) -> list[str]:
    warnings = []
    if n_rows < SMALL_BATCH_ROWS:
        warnings.append(
            f"Lote pequeno ({n_rows} linhas): os limites de alerta sobem para evitar "
            "falsos positivos, então só mudanças grandes são detectadas."
        )
    if extra_columns:
        warnings.append(f"Colunas ignoradas (o modelo não usa): {extra_columns}.")
    if not has_labels:
        warnings.append(
            "Lote sem rótulos: data drift e prediction drift foram medidos, mas não "
            "é possível afirmar se houve degradação de performance."
        )
    return warnings


def ingest_batch(
    session: Session,
    model_version: ModelVersion,
    content: bytes,
    *,
    filename: str,
    label: str | None,
    max_bytes: int,
    rules_path: Path,
) -> Batch:
    """Valida o CSV, roda o monitoramento, avalia os alertas e salva tudo.

    Levanta `UploadValidationError` (sem salvar nada) se o arquivo for inválido.
    """
    df = read_csv_upload(content, max_bytes)
    model, metadata, reference = load_artifacts(model_version.artifacts_path)
    expected = expected_schema(reference, metadata["features"])
    comparison = compare_schema(expected, df)
    if not comparison.ok:
        raise UploadValidationError(
            "O lote não tem o formato que o modelo espera.", comparison.error_messages()
        )
    if len(df) < MIN_BATCH_ROWS:
        raise UploadValidationError(
            f"O lote tem {len(df)} linhas; o mínimo é {MIN_BATCH_ROWS} para medir drift."
        )
    df = coerce_to_schema(expected, df)

    report = monitor_batch(model, metadata, reference, df, has_labels=comparison.has_target)
    rules = cached_rules(rules_path.as_posix())
    alerts = evaluate_alerts(report, rules)
    metric_by_rule = {rule.id: rule.metric for rule in rules}

    batch = Batch(
        model_version_id=model_version.id,
        filename=Path(filename).name[:255] or "upload.csv",
        label=label,
        n_rows=len(df),
        has_labels=comparison.has_target,
        profile=to_jsonable(profile_dataframe(df)),
        schema_check=to_jsonable(comparison.to_dict()),
    )
    warnings = batch_warnings(len(df), comparison.extra_columns, comparison.has_target)
    batch.report = _report_record(report, warnings)
    batch.report.alerts = [
        AlertRecord(
            rule_id=alert.rule_id,
            metric=metric_by_rule.get(alert.rule_id, "unknown"),
            severity=alert.severity,
            value=finite_or_none(alert.evidence.get("value")),
            message=alert.message,
            evidence=to_jsonable(alert.evidence),
        )
        for alert in alerts
    ]
    session.add(batch)
    session.commit()
    logger.info("Lote %s processado: %d linhas, %d alertas", batch.id, batch.n_rows, len(alerts))
    return batch


def _report_record(report: MonitoringReport, warnings: list[str]) -> Report:
    performance = report.performance
    metrics = performance.metrics or {}
    return Report(
        n_features=len(report.features),
        n_drifted_features=len(report.drifted_features),
        drifted_share=report.drifted_share,
        prediction_psi=report.prediction.psi,
        prediction_ks_p_value=report.prediction.ks_p_value,
        mean_proba_reference=report.prediction.mean_reference,
        mean_proba_current=report.prediction.mean_current,
        performance_status=performance.status,
        roc_auc=finite_or_none(metrics.get("roc_auc")),
        roc_auc_drop=finite_or_none(performance.roc_auc_drop),
        payload=to_jsonable(
            {
                "prediction": report.prediction.to_dict(),
                "performance": performance.to_dict(),
                "warnings": warnings,
            }
        ),
        features=[
            FeatureDriftRecord(
                feature=f.feature,
                kind=f.kind,
                test=f.test,
                statistic=finite_or_none(f.statistic),
                p_value=finite_or_none(f.p_value),
                p_value_adjusted=finite_or_none(f.p_value_adjusted),
                effect_size_name=f.effect_size_name,
                effect_size=finite_or_none(f.effect_size),
                psi=finite_or_none(f.psi),
                missing_rate_reference=f.missing_rate_reference,
                missing_rate_current=f.missing_rate_current,
                missing_p_value_adjusted=finite_or_none(f.missing_p_value_adjusted),
                drift_detected=f.drift_detected,
            )
            for f in report.features
        ],
    )


def get_batch(session: Session, batch_id: int) -> Batch:
    batch = session.get(Batch, batch_id)
    if batch is None:
        raise NotFoundError(f"Lote {batch_id} não encontrado.")
    return batch


def list_batches(session: Session, model_id: int) -> list[Batch]:
    get_model(session, model_id)
    query = (
        select(Batch)
        .where(Batch.model_version_id == model_id)
        .order_by(Batch.uploaded_at, Batch.id)
        # Carrega relatórios e alertas junto (evita uma consulta por lote).
        .options(selectinload(Batch.report).selectinload(Report.alerts))
    )
    return list(session.scalars(query))


def delete_batch(session: Session, batch_id: int) -> None:
    session.delete(get_batch(session, batch_id))
    session.commit()


# ------------------------------------------------------------------ alertas


def list_alerts(
    session: Session,
    *,
    model_id: int | None = None,
    severity: str | None = None,
    acknowledged: bool | None = None,
    limit: int = 100,
) -> list[AlertRecord]:
    query = select(AlertRecord).join(Report).join(Batch).options(selectinload(AlertRecord.report))
    if model_id is not None:
        query = query.where(Batch.model_version_id == model_id)
    if severity is not None:
        query = query.where(AlertRecord.severity == severity)
    if acknowledged is not None:
        column = AlertRecord.acknowledged_at
        query = query.where(column.is_not(None) if acknowledged else column.is_(None))
    query = query.order_by(AlertRecord.created_at.desc(), AlertRecord.id.desc()).limit(limit)
    return list(session.scalars(query))


def count_alerts(
    session: Session, *, model_id: int | None = None, acknowledged: bool | None = None
) -> dict[str, int]:
    """Total de alertas por severidade (sem o limite da listagem)."""
    query = select(AlertRecord.severity, func.count()).join(Report).join(Batch)
    if model_id is not None:
        query = query.where(Batch.model_version_id == model_id)
    if acknowledged is not None:
        column = AlertRecord.acknowledged_at
        query = query.where(column.is_not(None) if acknowledged else column.is_(None))
    rows = session.execute(query.group_by(AlertRecord.severity)).all()
    return {severity: int(total) for severity, total in rows}


def acknowledge_alert(session: Session, alert_id: int) -> AlertRecord:
    alert = session.get(AlertRecord, alert_id)
    if alert is None:
        raise NotFoundError(f"Alerta {alert_id} não encontrado.")
    if alert.acknowledged_at is None:
        alert.acknowledged_at = utc_now()
        session.commit()
    return alert
