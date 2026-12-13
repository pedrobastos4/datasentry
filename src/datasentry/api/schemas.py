"""Formato das respostas da API (Pydantic).

Esses modelos definem o contrato da API: o FastAPI valida as respostas com
eles e gera a documentação em /docs a partir deles.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from datasentry.db.models import AlertRecord, Batch, ModelVersion, Report


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class HealthOut(BaseModel):
    status: str
    database: str


class ModelOut(ORMModel):
    id: int
    version: str
    algorithm: str
    registered_at: datetime
    reference_roc_auc: float | None
    reference_period_end: str | None
    threshold: float
    features: list[str]
    test_metrics: dict[str, Any]

    @classmethod
    def from_record(cls, record: ModelVersion) -> ModelOut:
        metadata = record.model_metadata
        return cls(
            id=record.id,
            version=record.version,
            algorithm=record.algorithm,
            registered_at=record.registered_at,
            reference_roc_auc=record.reference_roc_auc,
            reference_period_end=record.reference_period_end,
            threshold=float(metadata.get("threshold", 0.5)),
            features=list(metadata.get("features", [])),
            test_metrics=dict(metadata.get("test_metrics", {})),
        )


class AlertOut(ORMModel):
    id: int
    batch_id: int
    rule_id: str
    metric: str
    severity: str
    value: float | None
    message: str
    evidence: dict[str, Any]
    created_at: datetime
    acknowledged_at: datetime | None

    @classmethod
    def from_record(cls, record: AlertRecord) -> AlertOut:
        return cls.model_validate({**_columns(record), "batch_id": record.report.batch_id})


class ReportSummary(ORMModel):
    n_features: int
    n_drifted_features: int
    drifted_share: float
    prediction_psi: float
    mean_proba_reference: float
    mean_proba_current: float
    performance_status: str = Field(description="'computed' ou 'not_verifiable' (sem rótulos)")
    roc_auc: float | None
    roc_auc_drop: float | None
    roc_auc_drop_se: float | None = Field(
        default=None, description="Erro padrão da queda de AUC (Hanley & McNeil)"
    )
    label_coverage: float = Field(default=0.0, description="Fração das linhas com rótulo")


class AlertRuleOut(BaseModel):
    id: str
    metric: str
    description: str
    warning: float
    critical: float
    rationale: str
    require_drift_detected: bool
    significance_warning: float | None
    significance_critical: float | None


class BatchSummary(ORMModel):
    id: int
    model_version_id: int
    filename: str
    label: str | None
    uploaded_at: datetime
    n_rows: int
    has_labels: bool
    report: ReportSummary | None
    alert_counts: dict[str, int]
    warnings: list[str]

    @classmethod
    def from_record(cls, record: Batch) -> BatchSummary:
        return cls.model_validate(_batch_fields(record))


class BatchDetail(BatchSummary):
    profile: dict[str, Any]
    schema_check: dict[str, Any]
    alerts: list[AlertOut]

    @classmethod
    def from_record(cls, record: Batch) -> BatchDetail:
        alerts = record.report.alerts if record.report else []
        return cls.model_validate(
            {
                **_batch_fields(record),
                "profile": record.profile,
                "schema_check": record.schema_check,
                "alerts": [AlertOut.from_record(a) for a in alerts],
            }
        )


class FeatureDriftOut(ORMModel):
    feature: str
    kind: str
    test: str
    statistic: float | None
    p_value: float | None
    p_value_adjusted: float | None
    effect_size_name: str
    effect_size: float | None
    psi: float | None
    missing_rate_reference: float
    missing_rate_current: float
    missing_p_value_adjusted: float | None
    drift_detected: bool


class ReportOut(ReportSummary):
    batch_id: int
    created_at: datetime
    features: list[FeatureDriftOut]
    prediction: dict[str, Any]
    performance: dict[str, Any]
    warnings: list[str]

    @classmethod
    def from_record(cls, record: Report) -> ReportOut:
        return cls.model_validate(
            {
                **_columns(record),
                "features": record.features,
                "prediction": record.payload.get("prediction", {}),
                "performance": record.payload.get("performance", {}),
                "warnings": record.payload.get("warnings", []),
            }
        )


def _columns(record: Any) -> dict[str, Any]:
    return {c.key: getattr(record, c.key) for c in record.__table__.columns}


def _batch_fields(record: Batch) -> dict[str, Any]:
    counts: dict[str, int] = {}
    warnings: list[str] = []
    if record.report is not None:
        for alert in record.report.alerts:
            counts[alert.severity] = counts.get(alert.severity, 0) + 1
        warnings = list(record.report.payload.get("warnings", []))
    return {
        **_columns(record),
        "report": record.report,
        "alert_counts": counts,
        "warnings": warnings,
    }
