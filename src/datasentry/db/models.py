"""Tabelas do banco (ORM do SQLAlchemy 2.0).

    model_versions 1───N batches 1───1 reports 1───N feature_drift
                                              1───N alerts

- `model_versions`: cada modelo treinado (uma pasta em artifacts/).
- `batches`: cada lote de produção enviado (CSV), com perfil e checagem de schema.
- `reports`: o resultado do monitoramento do lote. As métricas principais têm
  colunas próprias (para filtrar e montar séries no dashboard); o relatório
  completo fica em `payload` (JSON).
- `feature_drift`: uma linha por feature por relatório.
- `alerts`: alertas gerados pelas regras de `configs/alerts.yaml`.

As mudanças de schema são feitas só por migrations do Alembic (pasta migrations/).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# JSONB no PostgreSQL (binário, indexável); JSON genérico em outros bancos.
JsonType = JSON().with_variant(JSONB(), "postgresql")


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JsonType, datetime: DateTime(timezone=True)}


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String(64), unique=True)
    algorithm: Mapped[str] = mapped_column(String(100))
    artifacts_path: Mapped[str] = mapped_column(Text)
    reference_roc_auc: Mapped[float | None]
    reference_period_end: Mapped[str | None] = mapped_column(String(7))
    model_metadata: Mapped[dict[str, Any]]
    registered_at: Mapped[datetime] = mapped_column(default=utc_now)

    batches: Mapped[list[Batch]] = relationship(back_populates="model_version")


class Batch(Base):
    __tablename__ = "batches"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(255))
    label: Mapped[str | None] = mapped_column(String(100))  # ex.: "2009-07"
    uploaded_at: Mapped[datetime] = mapped_column(default=utc_now, index=True)
    n_rows: Mapped[int]
    has_labels: Mapped[bool]
    profile: Mapped[dict[str, Any]]
    schema_check: Mapped[dict[str, Any]]

    model_version: Mapped[ModelVersion] = relationship(back_populates="batches")
    report: Mapped[Report | None] = relationship(
        back_populates="batch", cascade="all, delete-orphan", uselist=False
    )


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey("batches.id", ondelete="CASCADE"), unique=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    n_features: Mapped[int]
    n_drifted_features: Mapped[int]
    drifted_share: Mapped[float]
    prediction_psi: Mapped[float]
    prediction_ks_p_value: Mapped[float]
    mean_proba_reference: Mapped[float]
    mean_proba_current: Mapped[float]
    performance_status: Mapped[str] = mapped_column(String(32))
    roc_auc: Mapped[float | None]
    roc_auc_drop: Mapped[float | None]
    payload: Mapped[dict[str, Any]]

    batch: Mapped[Batch] = relationship(back_populates="report")
    features: Mapped[list[FeatureDriftRecord]] = relationship(
        back_populates="report", cascade="all, delete-orphan", order_by="FeatureDriftRecord.id"
    )
    alerts: Mapped[list[AlertRecord]] = relationship(
        back_populates="report", cascade="all, delete-orphan", order_by="AlertRecord.id"
    )

    # Valores que só existem no relatório completo (payload), expostos como
    # atributos para o resumo da API.
    @property
    def roc_auc_drop_se(self) -> float | None:
        value = self.payload.get("performance", {}).get("roc_auc_drop_se")
        return None if value is None else float(value)

    @property
    def label_coverage(self) -> float:
        return float(self.payload.get("performance", {}).get("label_coverage") or 0.0)


class FeatureDriftRecord(Base):
    __tablename__ = "feature_drift"

    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    feature: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))
    test: Mapped[str] = mapped_column(String(20))
    statistic: Mapped[float | None]
    p_value: Mapped[float | None]
    p_value_adjusted: Mapped[float | None]
    effect_size_name: Mapped[str] = mapped_column(String(50))
    effect_size: Mapped[float | None]
    psi: Mapped[float | None]
    missing_rate_reference: Mapped[float]
    missing_rate_current: Mapped[float]
    missing_p_value_adjusted: Mapped[float | None]
    drift_detected: Mapped[bool]

    report: Mapped[Report] = relationship(back_populates="features")

    __table_args__ = (Index("ix_feature_drift_feature", "feature"),)


class AlertRecord(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    rule_id: Mapped[str] = mapped_column(String(100))
    metric: Mapped[str] = mapped_column(String(50))
    severity: Mapped[str] = mapped_column(String(20), index=True)
    value: Mapped[float | None]
    message: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(default=utc_now, index=True)
    acknowledged_at: Mapped[datetime | None]

    report: Mapped[Report] = relationship(back_populates="alerts")
