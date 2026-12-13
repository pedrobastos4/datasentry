"""Testes do script que envia os meses de produção para a API (com uma API falsa)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from datasentry.dashboard.client import ApiError

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "load_production_months.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("load_production_months", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeApi:
    """Grava o que o script enviaria para a API."""

    instances: list[FakeApi] = []

    def __init__(self, base_url: str) -> None:
        self.uploads: list[dict[str, Any]] = []
        self.deleted: list[int] = []
        self.fail = False
        FakeApi.instances.append(self)

    def sync_models(self) -> list[dict[str, Any]]:
        return [
            {"id": 1, "version": "20250101T000000Z", "reference_period_end": "2008-12"},
            {"id": 2, "version": "20260101T000000Z", "reference_period_end": "2008-12"},
        ]

    def list_batches(self, model_id: int) -> list[dict[str, Any]]:
        return [{"id": 10}, {"id": 11}]

    def delete_batch(self, batch_id: int) -> None:
        self.deleted.append(batch_id)

    def upload_batch(
        self, model_id: int, filename: str, content: bytes, label: str | None = None
    ) -> dict[str, Any]:
        header = content.decode().splitlines()[0].split(";")
        self.uploads.append({"model_id": model_id, "label": label, "has_y": "y" in header})
        return {
            "n_rows": 80,
            "alert_counts": {},
            "report": {"n_drifted_features": 1, "prediction_psi": 0.1, "roc_auc": None},
        }


@pytest.fixture
def data_file(bank_like: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "bank.csv"
    bank_like.to_csv(path, sep=";", index=False)
    return path


def test_sends_each_production_month_to_newest_model(
    data_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script()
    monkeypatch.setattr(script, "ApiClient", FakeApi)

    code = script.main(
        [
            "--api-url",
            "http://x",
            "--data",
            str(data_file),
            "--reset",
            "--unlabeled-from",
            "2009-04",
        ]
    )

    api = FakeApi.instances[-1]
    assert code == 0
    assert api.deleted == [10, 11]
    # Dados sintéticos: produção (após 2008-12) = 2009-03, 2009-04, 2009-05.
    assert [u["label"] for u in api.uploads] == ["2009-03", "2009-04", "2009-05"]
    assert {u["model_id"] for u in api.uploads} == {2}
    assert [u["has_y"] for u in api.uploads] == [True, False, False]


def test_stops_on_api_validation_error(data_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class RejectingApi(FakeApi):
        def upload_batch(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise ApiError(422, "Formato errado.", ["Colunas ausentes."])

    script = load_script()
    monkeypatch.setattr(script, "ApiClient", RejectingApi)

    assert script.main(["--api-url", "http://x", "--data", str(data_file)]) == 1
