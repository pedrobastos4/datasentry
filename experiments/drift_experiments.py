"""Experimentos da Fase 3B (resultados em docs/experiments.md).

Uso, na raiz do projeto e com o venv ativo (precisa de um modelo treinado):

    python experiments/drift_experiments.py              # todos
    python experiments/drift_experiments.py --only power
    python experiments/drift_experiments.py --repetitions 50

Desenho:
- Comparação (referência): a amostra salva no treino (conjunto de teste).
- Lotes "sem drift": sorteados do conjunto de VALIDAÇÃO da referência, que é
  do mesmo período mas independente da amostra de comparação.
- Drift: aplicado a esses lotes com `datasentry.monitoring.simulation`.
- Cada repetição usa a seed BASE_SEED + repetição; tudo é reproduzível.

Experimentos:
1. power: poder de detecção × tipo e intensidade de drift (lotes de 500).
2. false_positives: falsos positivos × tamanho do lote, sem drift.
3. calibration: limites que dão ~5% e ~1% de falsos positivos (a partir do 2).
4. drift_vs_auc: relação entre drift e queda de ROC-AUC (meses reais + simulações).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from datasentry.data.bank import (
    add_period_columns,
    load_bank_marketing,
    prepare_features,
    split_reference_production,
)
from datasentry.models.persistence import (
    REFERENCE_PROBA_COLUMN,
    latest_model_dir,
    load_model,
    load_reference_sample,
)
from datasentry.models.train import DEFAULT_ARTIFACTS_DIR, split_train_val_test
from datasentry.monitoring.alerts import AlertRule, evaluate_alerts, load_rules
from datasentry.monitoring.report import build_report
from datasentry.monitoring.simulation import (
    concept_drift,
    inject_missing,
    permute_labels,
    prior_shift,
    shift_categorical,
    shift_numeric,
)

RESULTS_DIR = Path("experiments") / "results"
BASE_SEED = 2026
POWER_BATCH_SIZE = 500
FP_BATCH_SIZES = (100, 250, 500, 1000, 2000)

logger = logging.getLogger(__name__)

# Transformação: (x, y, seed) -> (x, y, params)
Scenario = Callable[[pd.DataFrame, pd.Series, int], tuple[pd.DataFrame, pd.Series, dict[str, Any]]]


@dataclass
class Context:
    model: Pipeline
    metadata: dict[str, Any]
    rules: list[AlertRule]
    features: list[str]
    reference_x: pd.DataFrame
    reference_proba: np.ndarray
    pool_x: pd.DataFrame
    pool_y: pd.Series
    pool_auc: float
    production: pd.DataFrame


def load_context() -> Context:
    model_dir = latest_model_dir(DEFAULT_ARTIFACTS_DIR)
    model, metadata = load_model(model_dir)
    reference_sample = load_reference_sample(model_dir)
    features = metadata["features"]

    # Refaz o mesmo split do treino (mesma seed) para obter a validação.
    df = add_period_columns(load_bank_marketing())
    reference, production = split_reference_production(df, metadata["reference_period"]["end"])
    x, y = prepare_features(reference.drop_duplicates())
    splits = split_train_val_test(x, y, metadata["seed"])

    # Confere que o split refeito é o mesmo do treino: o teste refeito tem que
    # ser igual à amostra de referência salva.
    if len(splits.x_test) != len(reference_sample) or not np.allclose(
        splits.x_test["age"].to_numpy(), reference_sample["age"].to_numpy()
    ):
        raise RuntimeError("O split refeito não bate com a amostra de referência salva.")

    pool_x = splits.x_val[features].reset_index(drop=True)
    pool_y = splits.y_val.reset_index(drop=True)
    return Context(
        model=model,
        metadata=metadata,
        rules=load_rules(),
        features=features,
        reference_x=reference_sample[features],
        reference_proba=reference_sample[REFERENCE_PROBA_COLUMN].to_numpy(),
        pool_x=pool_x,
        pool_y=pool_y,
        # AUC do conjunto de validação inteiro: centro da distribuição sem drift.
        pool_auc=float(roc_auc_score(pool_y, model.predict_proba(pool_x)[:, 1])),
        production=production,
    )


def evaluate_batch(ctx: Context, x: pd.DataFrame, y: pd.Series | None) -> dict[str, Any]:
    """Roda o monitoramento completo num lote e resume o que interessa."""
    proba = ctx.model.predict_proba(x[ctx.features])[:, 1]
    report = build_report(
        ctx.reference_x,
        x[ctx.features],
        ctx.reference_proba,
        proba,
        ctx.metadata["test_metrics"],
        y,
        threshold=ctx.metadata["threshold"],
    )
    alerts = evaluate_alerts(report, ctx.rules)
    feature_alerts = {a.evidence["feature"] for a in alerts if a.rule_id == "feature_psi"}
    return {
        "drifted": set(report.drifted_features),
        "feature_alerts": feature_alerts,
        "max_feature_psi": max(f.psi for f in report.features),
        "prediction_psi": report.prediction.psi,
        "prediction_alert": any(a.rule_id == "prediction_psi" for a in alerts),
        "auc": None
        if report.performance.metrics is None
        else report.performance.metrics["roc_auc"],
        "auc_drop": report.performance.roc_auc_drop,
        "auc_alert": any(a.rule_id == "roc_auc_drop" for a in alerts),
    }


def sample_pool(ctx: Context, n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rows = np.random.default_rng(seed).choice(len(ctx.pool_x), size=n, replace=False)
    return ctx.pool_x.iloc[rows].reset_index(drop=True), ctx.pool_y.iloc[rows].reset_index(
        drop=True
    )


# ------------------------------------------------------------------ cenários


def no_drift(
    x: pd.DataFrame, y: pd.Series, seed: int
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    return x, y, {"type": "none", "seed": seed}


def numeric_shift(column: str, k: float) -> Scenario:
    def apply(
        x: pd.DataFrame, y: pd.Series, seed: int
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        new_x, params = shift_numeric(x, column, k, seed)
        return new_x, y, params

    return apply


def categorical_shift(column: str, category: str, share: float) -> Scenario:
    def apply(
        x: pd.DataFrame, y: pd.Series, seed: int
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        new_x, params = shift_categorical(x, column, category, share, seed)
        return new_x, y, params

    return apply


def missing(column: str, fraction: float) -> Scenario:
    def apply(
        x: pd.DataFrame, y: pd.Series, seed: int
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        new_x, params = inject_missing(x, column, fraction, seed)
        return new_x, y, params

    return apply


def concept(fraction: float) -> Scenario:
    """Concept drift puro: embaralha os rótulos de uma fração das linhas."""

    def apply(
        x: pd.DataFrame, y: pd.Series, seed: int
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        new_y, params = permute_labels(y, fraction, seed)
        return x, new_y, params

    return apply


def concept_subgroup(fraction: float) -> Scenario:
    """Inverte rótulos de clientes contatados por celular (concept + prior shift)."""

    def apply(
        x: pd.DataFrame, y: pd.Series, seed: int
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        new_y, params = concept_drift(x, y, x["contact"] == "cellular", fraction, seed)
        return x, new_y, {**params, "subgroup": "contact == cellular"}

    return apply


# --------------------------------------------------------------- experimentos


def experiment_power(ctx: Context, repetitions: int) -> pd.DataFrame:
    retired_share = float((ctx.pool_x["job"] == "retired").mean())
    scenarios: list[tuple[str, str, str | None, float, Scenario]] = [
        ("controle", "nenhum", None, 0.0, no_drift),
        *[
            ("covariate", "age +k desvios", "age", k, numeric_shift("age", k))
            for k in (0.1, 0.25, 0.5, 1.0)
        ],
        *[
            ("covariate", "euribor3m +k desvios", "euribor3m", k, numeric_shift("euribor3m", k))
            for k in (0.1, 0.25, 0.5)
        ],
        *[
            (
                "covariate",
                "job=retired (participação)",
                "job",
                s,
                categorical_shift("job", "retired", s),
            )
            for s in (0.08, 0.15, 0.30)
        ],
        *[
            ("covariate", "age ausente (fração)", "age", f, missing("age", f))
            for f in (0.05, 0.10, 0.30)
        ],
        *[
            ("concept", "rótulos embaralhados (fração)", None, f, concept(f))
            for f in (0.25, 0.5, 1.0)
        ],
        *[
            ("concept+prior", "rótulos invertidos (celular)", None, f, concept_subgroup(f))
            for f in (0.3,)
        ],
    ]
    rows = []
    for family, name, target, intensity, scenario in scenarios:
        for rep in range(repetitions):
            seed = BASE_SEED + rep
            x, y = sample_pool(ctx, POWER_BATCH_SIZE, seed)
            x, y, _ = scenario(x, y, seed)
            rows.append(_power_row(ctx, family, name, target, intensity, rep, x, y))
    # Prior shift reamostra do conjunto de validação inteiro (precisa de positivos suficientes).
    for rate in (0.15, 0.30, 0.50):
        for rep in range(repetitions):
            seed = BASE_SEED + rep
            x, y, _ = prior_shift(ctx.pool_x, ctx.pool_y, rate, POWER_BATCH_SIZE, seed)
            rows.append(_power_row(ctx, "prior", "taxa de positivos", None, rate, rep, x, y))
    logger.info("Referência de comparação: participação de 'retired' = %.4f", retired_share)
    return pd.DataFrame(rows)


def _power_row(
    ctx: Context,
    family: str,
    name: str,
    target: str | None,
    intensity: float,
    rep: int,
    x: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    out = evaluate_batch(ctx, x, y)
    others = out["drifted"] - ({target} if target else set())
    return {
        "family": family,
        "scenario": name,
        "target": target,
        "intensity": intensity,
        "repetition": rep,
        "target_detected": (target in out["drifted"]) if target else None,
        "target_alert": (target in out["feature_alerts"]) if target else None,
        "n_other_features_drifted": len(others),
        "any_feature_drifted": bool(out["drifted"]),
        "prediction_psi": out["prediction_psi"],
        "prediction_alert": out["prediction_alert"],
        "auc": out["auc"],
        "auc_drop": out["auc_drop"],
        "auc_alert": out["auc_alert"],
        "positive_rate": float(y.mean()),
    }


def summarize_power(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["family", "scenario", "intensity"], sort=False)
    return grouped.agg(
        repeticoes=("repetition", "size"),
        deteccao_feature_alvo=("target_detected", "mean"),
        alerta_feature_alvo=("target_alert", "mean"),
        alguma_feature_com_drift=("any_feature_drifted", "mean"),
        alerta_previsao=("prediction_alert", "mean"),
        psi_previsao_mediano=("prediction_psi", "median"),
        alerta_auc=("auc_alert", "mean"),
        queda_auc_mediana=("auc_drop", "median"),
    ).reset_index()


def experiment_false_positives(ctx: Context, repetitions: int) -> pd.DataFrame:
    rows = []
    for n in FP_BATCH_SIZES:
        for rep in range(repetitions):
            x, y = sample_pool(ctx, n, BASE_SEED + rep)
            out = evaluate_batch(ctx, x, y)
            rows.append(
                {
                    "batch_size": n,
                    "repetition": rep,
                    "n_features_drifted": len(out["drifted"]),
                    "any_feature_alert": bool(out["feature_alerts"]),
                    "max_feature_psi": out["max_feature_psi"],
                    "prediction_psi": out["prediction_psi"],
                    "prediction_alert": out["prediction_alert"],
                    "auc": out["auc"],
                    "auc_drop": out["auc_drop"],
                    "auc_drop_vs_pool": None if out["auc"] is None else ctx.pool_auc - out["auc"],
                    "auc_alert": out["auc_alert"],
                }
            )
    return pd.DataFrame(rows)


def summarize_false_positives(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby("batch_size")
    return grouped.agg(
        repeticoes=("repetition", "size"),
        alguma_feature_com_drift=("n_features_drifted", lambda s: float((s > 0).mean())),
        alerta_de_feature=("any_feature_alert", "mean"),
        maior_psi_feature_ao_menos_010=("max_feature_psi", lambda s: float((s >= 0.10).mean())),
        alerta_previsao=("prediction_alert", "mean"),
        alerta_auc=("auc_alert", "mean"),
        auc_indefinido=("auc_drop", lambda s: float(s.isna().mean())),
    ).reset_index()


def experiment_calibration(fp_runs: pd.DataFrame) -> pd.DataFrame:
    """Percentis 95 e 99 sem drift: limites que dariam ~5% e ~1% de falsos positivos."""
    rows = []
    for n, group in fp_runs.groupby("batch_size"):
        # Queda medida contra o AUC do próprio conjunto de onde os lotes vêm,
        # para isolar a variação causada só pelo tamanho do lote.
        auc_drop = group["auc_drop_vs_pool"].dropna()
        rows.append(
            {
                "batch_size": n,
                "psi_previsao_p95": group["prediction_psi"].quantile(0.95),
                "psi_previsao_p99": group["prediction_psi"].quantile(0.99),
                "maior_psi_feature_p95": group["max_feature_psi"].quantile(0.95),
                "queda_auc_p95": auc_drop.quantile(0.95),
                "queda_auc_p99": auc_drop.quantile(0.99),
                "desvio_padrao_auc": auc_drop.std(),
            }
        )
    return pd.DataFrame(rows)


def experiment_drift_vs_auc(ctx: Context, power_runs: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Spearman entre medidas de drift e queda de AUC."""
    monthly = []
    for period, batch in ctx.production.groupby("period", sort=True):
        x, y = prepare_features(batch)
        out = evaluate_batch(ctx, x, y)
        monthly.append(
            {
                "period": period,
                "n": len(batch),
                "n_features_drifted": len(out["drifted"]),
                "prediction_psi": out["prediction_psi"],
                "auc_drop": out["auc_drop"],
            }
        )
    monthly_df = pd.DataFrame(monthly)
    monthly_df.to_csv(RESULTS_DIR / "drift_vs_auc_monthly.csv", index=False)

    rows = []
    for source, df in (
        ("meses reais", monthly_df),
        ("simulações", power_runs.dropna(subset=["auc_drop"])),
    ):
        drifted_col = (
            "n_features_drifted" if source == "meses reais" else "n_other_features_drifted"
        )
        for measure in ("prediction_psi", drifted_col):
            rho, p_value = stats.spearmanr(df[measure], df["auc_drop"])
            rows.append(
                {
                    "fonte": source,
                    "medida_de_drift": measure,
                    "n_lotes": len(df),
                    "spearman_rho": float(rho),
                    "p_valor": float(p_value),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["power", "false_positives", "drift_vs_auc"])
    parser.add_argument("--repetitions", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    pd.set_option("display.width", 200)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    logger.info(
        "Modelo %s; comparação n=%d; lotes do conjunto de validação (n=%d)",
        ctx.metadata["version"],
        len(ctx.reference_x),
        len(ctx.pool_x),
    )

    power_runs = None
    if args.only in (None, "power", "drift_vs_auc"):
        power_reps = max(args.repetitions // 2, 10)
        power_runs = experiment_power(ctx, power_reps)
        power_runs.to_csv(RESULTS_DIR / "power_runs.csv", index=False)
        summary = summarize_power(power_runs)
        summary.to_csv(RESULTS_DIR / "power_summary.csv", index=False)
        print("\n1. PODER DE DETECÇÃO (lotes de 500)\n", summary.round(3).to_string(index=False))

    if args.only in (None, "false_positives"):
        fp_runs = experiment_false_positives(ctx, args.repetitions)
        fp_runs.to_csv(RESULTS_DIR / "false_positive_runs.csv", index=False)
        fp_summary = summarize_false_positives(fp_runs)
        fp_summary.to_csv(RESULTS_DIR / "false_positive_summary.csv", index=False)
        print("\n2. FALSOS POSITIVOS (sem drift)\n", fp_summary.round(3).to_string(index=False))
        calibration = experiment_calibration(fp_runs)
        calibration.to_csv(RESULTS_DIR / "calibration.csv", index=False)
        print(
            "\n3. CALIBRAÇÃO (percentis sem drift)\n", calibration.round(4).to_string(index=False)
        )

    if args.only in (None, "drift_vs_auc") and power_runs is not None:
        correlations = experiment_drift_vs_auc(ctx, power_runs)
        correlations.to_csv(RESULTS_DIR / "drift_vs_auc.csv", index=False)
        print(
            "\n4. DRIFT × QUEDA DE AUC (Spearman)\n", correlations.round(4).to_string(index=False)
        )


if __name__ == "__main__":
    main()
