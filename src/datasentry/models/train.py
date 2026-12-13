"""Treina os três modelos, escolhe o melhor na validação e avalia no teste uma vez.

Uso, na raiz do projeto e com o venv ativo:

    python -m datasentry.models.train
    python -m datasentry.models.train --seed 7 --reference-end 2008-11

Fluxo (as regras de vazamento do CLAUDE.md estão marcadas com [!]):

1. Lê o CSV e reconstrói o período de cada linha.
2. Separa referência (até `reference_end`) e produção (depois). [!] O modelo
   só vê a referência; a produção fica para o monitoramento (Fase 3).
3. Remove duplicatas exatas da referência, para a mesma linha não cair no
   treino e no teste ao mesmo tempo. [!]
4. Divide a referência em treino / validação / teste (estratificado).
5. Treina cada modelo no treino [!] e compara pelo ROC-AUC da validação.
6. Avalia só o vencedor no teste, uma única vez. [!]
7. Salva o modelo (.joblib) e os metadados (.json) em artifacts/.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from datasentry.data.bank import (
    DEFAULT_REFERENCE_END,
    EXCLUDED_FEATURES,
    add_period_columns,
    load_bank_marketing,
    prepare_features,
    split_reference_production,
)
from datasentry.data.download import DEFAULT_OUTPUT
from datasentry.models.evaluation import DEFAULT_THRESHOLD, classification_metrics
from datasentry.models.persistence import (
    REFERENCE_PROBA_COLUMN,
    REFERENCE_TARGET_COLUMN,
    save_model,
    save_reference_sample,
)
from datasentry.models.pipeline import build_pipeline, candidate_models

DEFAULT_SEED = 42
DEFAULT_ARTIFACTS_DIR = Path("artifacts") / "bank_marketing"
SELECTION_METRIC = "roc_auc"
VAL_SIZE = 0.2
TEST_SIZE = 0.2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataSplits:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


@dataclass
class TrainingResult:
    model_name: str
    model: Pipeline
    metadata: dict[str, Any] = field(default_factory=dict)
    # Conjunto de teste (features + alvo + probabilidade prevista): é a
    # referência do monitoramento, porque as previsões são fora da amostra.
    reference_sample: pd.DataFrame | None = None


def split_train_val_test(
    x: pd.DataFrame,
    y: pd.Series,
    seed: int,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
) -> DataSplits:
    """Divide em treino/validação/teste mantendo a proporção de classes (estratificado)."""
    x_rest, x_test, y_rest, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed
    )
    # val_size é relativo ao total; dentro do "resto" ele vira val/(1 - test).
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest, random_state=seed
    )
    return DataSplits(x_train, x_val, x_test, y_train, y_val, y_test)


def select_best_model(
    splits: DataSplits, seed: int, threshold: float = DEFAULT_THRESHOLD
) -> tuple[str, Pipeline, dict[str, dict[str, Any]]]:
    """Treina cada candidato no treino e escolhe o de maior ROC-AUC na validação."""
    val_metrics: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, estimator in candidate_models(seed).items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(splits.x_train, splits.y_train)
        proba = pipeline.predict_proba(splits.x_val)[:, 1]
        val_metrics[name] = classification_metrics(splits.y_val, proba, threshold)
        fitted[name] = pipeline
        logger.info("%s: ROC-AUC validação = %.4f", name, val_metrics[name]["roc_auc"])

    best = max(val_metrics, key=lambda n: val_metrics[n][SELECTION_METRIC])
    return best, fitted[best], val_metrics


def train(
    raw: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    reference_end: str = DEFAULT_REFERENCE_END,
    threshold: float = DEFAULT_THRESHOLD,
) -> TrainingResult:
    """Núcleo do treino: recebe o DataFrame original e não lê nem grava arquivos."""
    df = add_period_columns(raw)
    reference, production = split_reference_production(df, reference_end)

    n_duplicates = int(reference.duplicated().sum())
    reference = reference.drop_duplicates()

    x, y = prepare_features(reference)
    splits = split_train_val_test(x, y, seed)
    best_name, best_model, val_metrics = select_best_model(splits, seed, threshold)

    # O teste é usado aqui, uma única vez, só para o modelo já escolhido.
    test_proba = best_model.predict_proba(splits.x_test)[:, 1]
    test_metrics = classification_metrics(splits.y_test, test_proba, threshold)
    reference_sample = splits.x_test.assign(
        **{REFERENCE_TARGET_COLUMN: splits.y_test, REFERENCE_PROBA_COLUMN: test_proba}
    )

    metadata: dict[str, Any] = {
        "model_name": best_name,
        "seed": seed,
        "selection_metric": SELECTION_METRIC,
        "threshold": threshold,
        "features": list(x.columns),
        "excluded_features": list(EXCLUDED_FEATURES),
        "reference_period": {
            "start": str(reference["period"].min()),
            "end": str(reference["period"].max()),
            "n_rows": len(reference),
            "n_duplicates_removed": n_duplicates,
        },
        "production_period": {
            "start": str(production["period"].min()),
            "end": str(production["period"].max()),
            "n_rows": len(production),
        },
        "split": {
            name: {"n_rows": len(part), "positive_rate": round(float(part.mean()), 4)}
            for name, part in (
                ("train", splits.y_train),
                ("validation", splits.y_val),
                ("test", splits.y_test),
            )
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    return TrainingResult(best_name, best_model, metadata, reference_sample)


def environment_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{pkg: package_version(pkg) for pkg in ("datasentry", "scikit-learn", "pandas", "numpy")},
    }


def run(
    data_path: Path = DEFAULT_OUTPUT,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    *,
    seed: int = DEFAULT_SEED,
    reference_end: str = DEFAULT_REFERENCE_END,
) -> Path:
    """Lê o CSV, treina e salva o modelo numa pasta com o nome da versão."""
    raw = load_bank_marketing(data_path)
    result = train(raw, seed=seed, reference_end=reference_end)

    created_at = datetime.now(UTC)
    model_version = created_at.strftime("%Y%m%dT%H%M%SZ")
    result.metadata = {
        "version": model_version,
        "created_at": created_at.isoformat(),
        "dataset": {
            "path": data_path.as_posix(),
            "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
            "n_rows": len(raw),
        },
        **result.metadata,
        "environment": environment_versions(),
    }
    directory = save_model(result.model, result.metadata, artifacts_dir / model_version)
    if result.reference_sample is not None:
        save_reference_sample(result.reference_sample, directory)
    logger.info("Modelo escolhido: %s", result.model_name)
    logger.info("Teste: %s", _summary(result.metadata["test_metrics"]))
    logger.info("Salvo em %s", directory)
    return directory


def _summary(metrics: dict[str, Any]) -> str:
    keys = ("roc_auc", "f1", "precision", "recall", "accuracy")
    return ", ".join(f"{k}={metrics[k]:.4f}" for k in keys)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Treina os modelos do DataSentry.")
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reference-end", default=DEFAULT_REFERENCE_END)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not args.data.exists():
        logger.error(
            "Dataset não encontrado em %s. Rode: python -m datasentry.data.download", args.data
        )
        return 1
    run(args.data, args.artifacts_dir, seed=args.seed, reference_end=args.reference_end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
