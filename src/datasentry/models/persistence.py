"""Salva e carrega modelos (.joblib) com seus metadados (.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"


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
