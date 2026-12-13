"""Testes de integração da API com PostgreSQL de verdade."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from datasentry.db.models import AlertRecord, Batch, FeatureDriftRecord
from tests.integration.conftest import MODEL_VERSION, to_csv_bytes

pytestmark = pytest.mark.integration


def upload(client: TestClient, model_id: int, df: pd.DataFrame, label: str | None = None) -> dict:  # type: ignore[type-arg]
    data = {"label": label} if label else {}
    response = client.post(
        f"/models/{model_id}/batches",
        files={"file": ("lote.csv", to_csv_bytes(df), "text/csv")},
        data=data,
    )
    return {"status": response.status_code, "body": response.json()}


# ---------------------------------------------------------------- sistema


def test_health_checks_database(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


# ---------------------------------------------------------------- modelos


def test_sync_registers_models_once_and_skips_incomplete_dirs(client: TestClient) -> None:
    first = client.post("/models/sync").json()
    second = client.post("/models/sync").json()

    assert [m["version"] for m in first] == [MODEL_VERSION]
    assert [m["id"] for m in second] == [m["id"] for m in first]
    assert len(client.get("/models").json()) == 1
    model = first[0]
    assert model["algorithm"] in {"logistic_regression", "decision_tree", "random_forest"}
    assert "age" in model["features"]
    assert model["reference_roc_auc"] is not None


def test_unknown_model_returns_404(client: TestClient) -> None:
    assert client.get("/models/999").status_code == 404


# ------------------------------------------------------------------ lotes


def test_labeled_batch_is_monitored_and_saved(
    client: TestClient,
    model_id: int,
    production_batch: pd.DataFrame,
    session_factory: sessionmaker[Session],
) -> None:
    result = upload(client, model_id, production_batch, label="2009-Q1")

    assert result["status"] == 201
    body = result["body"]
    assert body["label"] == "2009-Q1"
    assert body["n_rows"] == 240
    assert body["has_labels"] is True
    assert body["report"]["performance_status"] == "computed"
    assert body["report"]["roc_auc"] is not None
    assert body["profile"]["n_rows"] == 240

    report = client.get(f"/batches/{body['id']}/report").json()
    model = client.get(f"/models/{model_id}").json()
    assert [f["feature"] for f in report["features"]] == model["features"]
    assert report["performance"]["label_coverage"] == 1.0

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Batch)) == 1
        n_features = session.scalar(select(func.count()).select_from(FeatureDriftRecord))
        assert n_features == len(model["features"])


def test_unlabeled_batch_cannot_claim_degradation(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    body = upload(client, model_id, production_batch.drop(columns="y"))["body"]

    assert body["has_labels"] is False
    assert body["report"]["performance_status"] == "not_verifiable"
    assert body["report"]["roc_auc_drop"] is None
    assert all(a["metric"] != "roc_auc_drop" for a in body["alerts"])
    assert any("sem rótulos" in w for w in body["warnings"])


def test_partial_labels_are_recorded(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    production_batch.loc[:59, "y"] = None

    body = upload(client, model_id, production_batch)["body"]
    report = client.get(f"/batches/{body['id']}/report").json()

    assert report["performance"]["label_coverage"] == 0.75


def test_drifted_batch_raises_feature_alert_with_evidence(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    production_batch["age"] = production_batch["age"] + 40

    body = upload(client, model_id, production_batch)["body"]

    age_alerts = [a for a in body["alerts"] if a["evidence"].get("feature") == "age"]
    assert age_alerts and age_alerts[0]["severity"] == "critical"
    assert age_alerts[0]["metric"] == "feature_psi"
    assert age_alerts[0]["value"] == age_alerts[0]["evidence"]["value"]
    assert body["alert_counts"]["critical"] >= 1


def test_batches_are_listed_in_upload_order(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    upload(client, model_id, production_batch, label="a")
    upload(client, model_id, production_batch, label="b")

    labels = [b["label"] for b in client.get(f"/models/{model_id}/batches").json()]

    assert labels == ["a", "b"]


def test_comma_separated_csv_is_accepted(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    response = client.post(
        f"/models/{model_id}/batches",
        files={"file": ("lote.csv", to_csv_bytes(production_batch, sep=","), "text/csv")},
    )

    assert response.status_code == 201


# --------------------------------------------------------- uploads inválidos


def test_missing_column_is_rejected_and_nothing_is_saved(
    client: TestClient,
    model_id: int,
    production_batch: pd.DataFrame,
    session_factory: sessionmaker[Session],
) -> None:
    result = upload(client, model_id, production_batch.drop(columns="euribor3m"))

    assert result["status"] == 422
    assert any("euribor3m" in e for e in result["body"]["errors"])
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(Batch)) == 0


def test_wrong_type_is_rejected_with_example(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    production_batch["age"] = production_batch["age"].astype(object)
    production_batch.loc[0, "age"] = "trinta"

    result = upload(client, model_id, production_batch)

    assert result["status"] == 422
    assert any("trinta" in e for e in result["body"]["errors"])


def test_too_few_rows_is_rejected(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    result = upload(client, model_id, production_batch.head(10))

    assert result["status"] == 422
    assert "mínimo" in result["body"]["detail"]


def test_file_over_limit_returns_413(client: TestClient, model_id: int) -> None:
    big = b"age;job\n" + b"30;admin.\n" * 120_000  # ~1,2 MB (limite do teste: 1 MB)

    response = client.post(f"/models/{model_id}/batches", files={"file": ("big.csv", big)})

    assert response.status_code == 413


def test_upload_to_unknown_model_returns_404(
    client: TestClient, production_batch: pd.DataFrame
) -> None:
    assert upload(client, 999, production_batch)["status"] == 404


# ---------------------------------------------------------------- alertas


def test_alerts_can_be_filtered_and_acknowledged(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    production_batch["age"] = production_batch["age"] + 40
    upload(client, model_id, production_batch)

    critical = client.get("/alerts", params={"severity": "critical"}).json()
    assert critical and all(a["severity"] == "critical" for a in critical)

    alert_id = critical[0]["id"]
    acknowledged = client.post(f"/alerts/{alert_id}/acknowledge").json()
    assert acknowledged["acknowledged_at"] is not None

    pending = client.get("/alerts", params={"acknowledged": False}).json()
    assert alert_id not in [a["id"] for a in pending]
    assert client.get("/alerts", params={"severity": "info"}).status_code == 422


def test_acknowledging_unknown_alert_returns_404(client: TestClient) -> None:
    assert client.post("/alerts/999/acknowledge").status_code == 404


def test_deleting_batch_removes_report_and_alerts(
    client: TestClient,
    model_id: int,
    production_batch: pd.DataFrame,
    session_factory: sessionmaker[Session],
) -> None:
    production_batch["age"] = production_batch["age"] + 40
    batch_id = upload(client, model_id, production_batch)["body"]["id"]

    assert client.delete(f"/batches/{batch_id}").status_code == 204
    assert client.get(f"/batches/{batch_id}").status_code == 404
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AlertRecord)) == 0
        assert session.scalar(select(func.count()).select_from(FeatureDriftRecord)) == 0


def test_alert_rules_are_exposed_with_rationale(client: TestClient) -> None:
    rules = {r["id"]: r for r in client.get("/alert-rules").json()}

    assert "prediction_psi" in {r["metric"] for r in rules.values()}
    assert all(r["warning"] < r["critical"] for r in rules.values())
    assert all(r["rationale"] for r in rules.values())


def test_batch_summary_includes_auc_uncertainty(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    upload(client, model_id, production_batch)

    report = client.get(f"/models/{model_id}/batches").json()[0]["report"]

    assert report["roc_auc_drop_se"] > 0
    assert report["label_coverage"] == 1.0


def test_alert_counts_are_not_limited_by_listing(
    client: TestClient, model_id: int, production_batch: pd.DataFrame
) -> None:
    production_batch["age"] = production_batch["age"] + 40
    upload(client, model_id, production_batch)
    listed = client.get("/alerts", params={"limit": 1}).json()

    counts = client.get("/alerts/counts", params={"model_id": model_id}).json()

    assert len(listed) == 1
    assert sum(counts.values()) == len(client.get("/alerts").json()) > 1
    assert client.get("/alerts/counts", params={"acknowledged": True}).json() == {}


def test_cross_site_requests_are_refused(client: TestClient) -> None:
    evil = {"Origin": "https://site-malicioso.example"}

    assert client.post("/alerts/1/acknowledge", headers=evil).status_code == 403
    assert client.get("/health", headers={"Host": "rebinding.example"}).status_code == 400
    # Sem Origin (dashboard, scripts) ou da própria origem: passa.
    assert client.post("/models/sync").status_code == 200
    assert client.post("/models/sync", headers={"Origin": "http://testserver"}).status_code == 200
