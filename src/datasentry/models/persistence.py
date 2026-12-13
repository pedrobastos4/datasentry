"""Salva e carrega modelos (.joblib) com seus metadados (.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"
REFERENCE_FILENAME = "reference_sample.csv"
REFERENCE_TARGET_COLUMN = "target"
REFERENCE_PROBA_COLUMN = "predicted_proba"


def save_model(model: Pipeline, metadata: dict[str, Any], directory: Path) -> Path:
    """Grava o modelo e os metadados em `directory` (criada se não existir)."""
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / MODEL_FILENAME)
    (directory / METADATA_FILENAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return directory


def load_model(directory: Path) -> tuple[Pipeline, dict[str, Any]]:
    """Carrega o modelo e os metadados.

    Atenção: joblib usa pickle, que executa código ao carregar. Só carregue
    arquivos gerados por você mesmo.
    """
    model: Pipeline = joblib.load(directory / MODEL_FILENAME)
    metadata: dict[str, Any] = json.loads(
        (directory / METADATA_FILENAME).read_text(encoding="utf-8")
    )
    return model, metadata


def save_reference_sample(sample: pd.DataFrame, directory: Path) -> Path:
    """Grava a amostra de referência do monitoramento (features, alvo e probabilidade)."""
    path = directory / REFERENCE_FILENAME
    sample.to_csv(path, index=False)
    return path


def load_reference_sample(directory: Path) -> pd.DataFrame:
    return pd.read_csv(directory / REFERENCE_FILENAME)


def latest_model_dir(artifacts_dir: Path) -> Path:
    """Pasta do modelo mais recente (as versões são carimbos de data, ordenáveis)."""
    versions = sorted(p for p in artifacts_dir.iterdir() if (p / MODEL_FILENAME).exists())
    if not versions:
        raise FileNotFoundError(
            f"Nenhum modelo em {artifacts_dir}. Rode: python -m datasentry.models.train"
        )
    return versions[-1]
