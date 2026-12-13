"""Rotas HTTP. Cada rota só traduz HTTP <-> service; a lógica está em service.py.

As rotas são funções normais (`def`, não `async def`): o monitoramento usa
CPU (pandas, scikit-learn) e o FastAPI roda funções normais numa thread
separada, sem travar as outras requisições.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from datasentry.api import service
from datasentry.api.schemas import (
    AlertOut,
    AlertRuleOut,
    BatchDetail,
    BatchSummary,
    HealthOut,
    ModelOut,
    ReportOut,
)
from datasentry.config import Settings, get_settings
from datasentry.db.session import get_session

router = APIRouter()
SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/health", response_model=HealthOut, tags=["sistema"])
def health(session: SessionDep, response: Response) -> HealthOut:
    """Verifica se a API está no ar e se o banco responde."""
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthOut(status="degraded", database="unavailable")
    return HealthOut(status="ok", database="ok")


# ------------------------------------------------------------------ modelos


@router.post("/models/sync", response_model=list[ModelOut], tags=["modelos"])
def sync_models(session: SessionDep, settings: SettingsDep) -> list[ModelOut]:
    """Registra no banco os modelos treinados que estão na pasta de artefatos."""
    return [ModelOut.from_record(m) for m in service.sync_models(session, settings.artifacts_dir)]


@router.get("/models", response_model=list[ModelOut], tags=["modelos"])
def list_models(session: SessionDep) -> list[ModelOut]:
    """Modelos registrados, do mais recente para o mais antigo."""
    return [ModelOut.from_record(m) for m in service.list_models(session)]


@router.get("/models/{model_id}", response_model=ModelOut, tags=["modelos"])
def get_model(model_id: int, session: SessionDep) -> ModelOut:
    return ModelOut.from_record(service.get_model(session, model_id))


# ------------------------------------------------------------------- lotes


@router.post(
    "/models/{model_id}/batches",
    response_model=BatchDetail,
    status_code=status.HTTP_201_CREATED,
    tags=["lotes"],
)
def upload_batch(
    model_id: int,
    session: SessionDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="CSV no formato do Bank Marketing (; ou ,)")],
    label: Annotated[str | None, Form(max_length=100, description="Ex.: 2009-07")] = None,
) -> BatchDetail:
    """Envia um lote de produção: valida, monitora, gera alertas e salva."""
    model = service.get_model(session, model_id)
    # O middleware (api/limits.py) já barra corpos grandes antes desta rota;
    # aqui o limite vale só para o arquivo, sem o envelope multipart.
    content = file.file.read(settings.max_upload_bytes + 1)
    batch = service.ingest_batch(
        session,
        model,
        content,
        filename=file.filename or "upload.csv",
        label=label,
        max_bytes=settings.max_upload_bytes,
        rules_path=settings.alerts_path,
    )
    return BatchDetail.from_record(batch)


@router.get("/models/{model_id}/batches", response_model=list[BatchSummary], tags=["lotes"])
def list_batches(model_id: int, session: SessionDep) -> list[BatchSummary]:
    """Lotes do modelo em ordem de envio (série temporal para o dashboard)."""
    return [BatchSummary.from_record(b) for b in service.list_batches(session, model_id)]


@router.get("/batches/{batch_id}", response_model=BatchDetail, tags=["lotes"])
def get_batch(batch_id: int, session: SessionDep) -> BatchDetail:
    return BatchDetail.from_record(service.get_batch(session, batch_id))


@router.get("/batches/{batch_id}/report", response_model=ReportOut, tags=["lotes"])
def get_report(batch_id: int, session: SessionDep) -> ReportOut:
    """Relatório completo: drift por feature, prediction drift e performance."""
    batch = service.get_batch(session, batch_id)
    if batch.report is None:
        raise service.NotFoundError(f"O lote {batch_id} não tem relatório.")
    return ReportOut.from_record(batch.report)


@router.delete("/batches/{batch_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["lotes"])
def delete_batch(batch_id: int, session: SessionDep) -> Response:
    """Apaga o lote com o relatório e os alertas dele."""
    service.delete_batch(session, batch_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ------------------------------------------------------------------ alertas


@router.get("/alerts", response_model=list[AlertOut], tags=["alertas"])
def list_alerts(
    session: SessionDep,
    model_id: int | None = None,
    severity: Literal["warning", "critical"] | None = None,
    acknowledged: bool | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[AlertOut]:
    """Alertas mais recentes primeiro, com filtros opcionais."""
    alerts = service.list_alerts(
        session,
        model_id=model_id,
        severity=severity,
        acknowledged=acknowledged,
        limit=limit,
    )
    return [AlertOut.from_record(a) for a in alerts]


@router.get("/alert-rules", response_model=list[AlertRuleOut], tags=["alertas"])
def list_alert_rules(settings: SettingsDep) -> list[AlertRuleOut]:
    """Regras de alerta em uso (configs/alerts.yaml), com limites e justificativas."""
    rules = service.cached_rules(settings.alerts_path.as_posix())
    return [AlertRuleOut.model_validate(asdict(rule)) for rule in rules]


@router.get("/alerts/counts", response_model=dict[str, int], tags=["alertas"])
def count_alerts(
    session: SessionDep, model_id: int | None = None, acknowledged: bool | None = None
) -> dict[str, int]:
    """Quantos alertas há de cada severidade (ex.: {"critical": 12, "warning": 3})."""
    return service.count_alerts(session, model_id=model_id, acknowledged=acknowledged)


@router.post("/alerts/{alert_id}/acknowledge", response_model=AlertOut, tags=["alertas"])
def acknowledge_alert(alert_id: int, session: SessionDep) -> AlertOut:
    """Marca o alerta como visto (não apaga: o histórico fica)."""
    return AlertOut.from_record(service.acknowledge_alert(session, alert_id))
