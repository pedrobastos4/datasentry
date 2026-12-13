"""Monitora cada mês do período de produção contra a referência.

Uso, na raiz do projeto e com o venv ativo (precisa de um modelo treinado):

    python experiments/monthly_monitoring.py

Saídas (regeneráveis por este script):
- experiments/results/monthly_monitoring.csv: uma linha por mês;
- experiments/results/monthly_monitoring_features.csv: uma linha por mês × feature.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from datasentry.data.bank import add_period_columns, load_bank_marketing, split_reference_production
from datasentry.models.persistence import latest_model_dir, load_model, load_reference_sample
from datasentry.models.train import DEFAULT_ARTIFACTS_DIR
from datasentry.monitoring.alerts import evaluate_alerts, load_rules
from datasentry.monitoring.report import monitor_batch

RESULTS_DIR = Path("experiments") / "results"

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model_dir = latest_model_dir(DEFAULT_ARTIFACTS_DIR)
    model, metadata = load_model(model_dir)
    reference_sample = load_reference_sample(model_dir)
    rules = load_rules()

    df = add_period_columns(load_bank_marketing())
    _, production = split_reference_production(df, metadata["reference_period"]["end"])

    summary_rows, feature_rows = [], []
    for period, batch in production.groupby("period", sort=True):
        report = monitor_batch(model, metadata, reference_sample, batch)
        alerts = evaluate_alerts(report, rules)
        perf = report.performance.metrics or {}
        summary_rows.append(
            {
                "period": period,
                "n": report.n_current,
                "positive_rate": round(float((batch["y"] == "yes").mean()), 4),
                "n_drifted_features": len(report.drifted_features),
                "drifted_features": ";".join(report.drifted_features),
                "prediction_psi": round(report.prediction.psi, 4),
                "mean_proba": round(report.prediction.mean_current, 4),
                "roc_auc": None if perf.get("roc_auc") is None else round(perf["roc_auc"], 4),
                "roc_auc_drop": None
                if report.performance.roc_auc_drop is None
                else round(report.performance.roc_auc_drop, 4),
                "recall": round(perf["recall"], 4) if perf else None,
                "precision": round(perf["precision"], 4) if perf else None,
                "n_critical": sum(a.severity == "critical" for a in alerts),
                "n_warning": sum(a.severity == "warning" for a in alerts),
            }
        )
        for f in report.features:
            feature_rows.append({"period": period, **f.to_dict()})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "monthly_monitoring.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(RESULTS_DIR / "monthly_monitoring_features.csv", index=False)
    logger.info("Modelo: %s (%s)", metadata["version"], metadata["model_name"])
    logger.info("Referência: ROC-AUC de teste %.4f", metadata["test_metrics"]["roc_auc"])
    print(summary.drop(columns="drifted_features").to_string(index=False))


if __name__ == "__main__":
    main()
