"""Regras de alerta lidas de YAML e avaliadas sobre um MonitoringReport.

Todo alerta carrega a evidência que o gerou (valores, limites, p-valores,
tamanho do lote), para que quem recebe possa conferir o motivo.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from datasentry.monitoring.performance import STATUS_COMPUTED
from datasentry.monitoring.report import MonitoringReport

DEFAULT_RULES_PATH = Path("configs") / "alerts.yaml"
SUPPORTED_METRICS = ("feature_psi", "drifted_feature_share", "prediction_psi", "roc_auc_drop")
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


class AlertConfigError(ValueError):
    """O arquivo de regras é inválido."""


@dataclass(frozen=True)
class AlertRule:
    id: str
    metric: str
    description: str
    warning: float
    critical: float
    rationale: str = ""
    require_drift_detected: bool = False

    def severity_for(self, value: float) -> str | None:
        if value >= self.critical:
            return SEVERITY_CRITICAL
        if value >= self.warning:
            return SEVERITY_WARNING
        return None


@dataclass(frozen=True)
class Alert:
    rule_id: str
    severity: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_rules(config: Any) -> list[AlertRule]:
    """Valida o conteúdo do YAML e devolve as regras."""
    if not isinstance(config, dict) or not isinstance(config.get("rules"), list):
        raise AlertConfigError("O arquivo precisa ter uma lista 'rules'.")
    rules: list[AlertRule] = []
    seen: set[str] = set()
    for position, item in enumerate(config["rules"], start=1):
        if not isinstance(item, dict):
            raise AlertConfigError(f"Regra {position}: precisa ser um mapeamento.")
        missing = {"id", "metric", "description", "warning", "critical"} - set(item)
        if missing:
            raise AlertConfigError(f"Regra {position}: campos ausentes {sorted(missing)}.")
        if item["metric"] not in SUPPORTED_METRICS:
            raise AlertConfigError(
                f"Regra '{item['id']}': métrica '{item['metric']}' não suportada. "
                f"Use uma de {list(SUPPORTED_METRICS)}."
            )
        if item["id"] in seen:
            raise AlertConfigError(f"Regra '{item['id']}' repetida.")
        try:
            warning, critical = float(item["warning"]), float(item["critical"])
        except (TypeError, ValueError) as exc:
            raise AlertConfigError(f"Regra '{item['id']}': limites precisam ser números.") from exc
        if not 0 <= warning < critical:
            raise AlertConfigError(
                f"Regra '{item['id']}': exige 0 <= warning < critical "
                f"(recebido warning={warning}, critical={critical})."
            )
        seen.add(item["id"])
        rules.append(
            AlertRule(
                id=str(item["id"]),
                metric=str(item["metric"]),
                description=str(item["description"]),
                warning=warning,
                critical=critical,
                rationale=str(item.get("rationale", "")),
                require_drift_detected=bool(item.get("require_drift_detected", False)),
            )
        )
    return rules


def load_rules(path: Path = DEFAULT_RULES_PATH) -> list[AlertRule]:
    with path.open(encoding="utf-8") as file:
        return parse_rules(yaml.safe_load(file))


def _alert(rule: AlertRule, value: float, message: str, evidence: dict[str, Any]) -> Alert | None:
    severity = rule.severity_for(value)
    if severity is None:
        return None
    full_evidence = {
        "value": value,
        "warning_threshold": rule.warning,
        "critical_threshold": rule.critical,
        **evidence,
    }
    return Alert(rule.id, severity, message, full_evidence)


def evaluate_alerts(report: MonitoringReport, rules: list[AlertRule]) -> list[Alert]:
    alerts: list[Alert | None] = []
    for rule in rules:
        if rule.metric == "feature_psi":
            for f in report.features:
                if rule.require_drift_detected and not f.drift_detected:
                    continue
                alerts.append(
                    _alert(
                        rule,
                        f.psi,
                        f"Drift na feature '{f.feature}' (PSI {f.psi:.3f}).",
                        {
                            "feature": f.feature,
                            "test": f.test,
                            "p_value_adjusted": f.p_value_adjusted,
                            "effect_size_name": f.effect_size_name,
                            "effect_size": f.effect_size,
                            "n_reference": f.n_reference,
                            "n_current": f.n_current,
                        },
                    )
                )
        elif rule.metric == "drifted_feature_share":
            alerts.append(
                _alert(
                    rule,
                    report.drifted_share,
                    f"{len(report.drifted_features)} de {len(report.features)} features com drift.",
                    {"drifted_features": report.drifted_features, "n_current": report.n_current},
                )
            )
        elif rule.metric == "prediction_psi":
            p = report.prediction
            alerts.append(
                _alert(
                    rule,
                    p.psi,
                    f"Distribuição das previsões mudou (PSI {p.psi:.3f}; média "
                    f"{p.mean_reference:.3f} -> {p.mean_current:.3f}).",
                    {
                        "ks_statistic": p.ks_statistic,
                        "ks_p_value": p.ks_p_value,
                        "mean_reference": p.mean_reference,
                        "mean_current": p.mean_current,
                        "n_current": p.n_current,
                    },
                )
            )
        elif rule.metric == "roc_auc_drop":
            perf = report.performance
            # Sem rótulos não existe medida de performance: nenhum alerta aqui.
            if perf.status != STATUS_COMPUTED or perf.roc_auc_drop is None:
                continue
            assert perf.metrics is not None
            alerts.append(
                _alert(
                    rule,
                    perf.roc_auc_drop,
                    f"ROC-AUC caiu {perf.roc_auc_drop:.3f} em relação à referência.",
                    {
                        "reference_roc_auc": perf.reference_roc_auc,
                        "current_roc_auc": perf.metrics["roc_auc"],
                        "label_coverage": perf.label_coverage,
                        "n_labeled": perf.metrics["n_samples"],
                    },
                )
            )
    return [a for a in alerts if a is not None]
