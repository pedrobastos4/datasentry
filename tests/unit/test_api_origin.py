"""Testes da proteção contra CSRF e DNS rebinding (sem banco de dados)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from datasentry.api.origin import OriginCheckMiddleware, host_without_port


def make_client(allowed: list[str]) -> TestClient:
    app = FastAPI()

    @app.get("/read")
    def read() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/write")
    def write() -> dict[str, bool]:
        return {"ok": True}

    app.add_middleware(OriginCheckMiddleware, allowed_hosts=lambda: allowed)
    return TestClient(app, base_url="http://127.0.0.1:8000")


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.1:8000", "127.0.0.1"), ("localhost", "localhost"), ("[::1]:8000", "::1"), ("", "")],
)
def test_host_without_port(host: str, expected: str) -> None:
    assert host_without_port(host) == expected


def test_local_requests_pass() -> None:
    client = make_client(["127.0.0.1", "localhost"])

    assert client.get("/read").status_code == 200
    assert client.post("/write").status_code == 200  # sem Origin (curl, dashboard)
    same_origin = {"Origin": "http://127.0.0.1:8000"}  # Swagger em /docs
    assert client.post("/write", headers=same_origin).status_code == 200


def test_post_from_other_site_is_refused() -> None:
    client = make_client(["127.0.0.1", "localhost"])

    response = client.post("/write", headers={"Origin": "https://site-malicioso.example"})

    assert response.status_code == 403
    assert response.json()["detail"] == "Origem não permitida."


def test_get_from_other_site_is_not_blocked_by_origin() -> None:
    # Leitura: o navegador já impede a página de ler a resposta (sem CORS).
    client = make_client(["127.0.0.1"])

    assert client.get("/read", headers={"Origin": "https://outro.example"}).status_code == 200


def test_unknown_host_is_refused() -> None:
    client = make_client(["127.0.0.1"])

    response = client.get("/read", headers={"Host": "rebinding.example:8000"})

    assert response.status_code == 400


def test_wildcard_disables_checks() -> None:
    client = make_client(["*"])

    assert client.post("/write", headers={"Origin": "https://x.example"}).status_code == 200
