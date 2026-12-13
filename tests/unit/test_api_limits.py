"""Testes do limite de tamanho do corpo (aplicado antes de o FastAPI ler o upload)."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from datasentry.api.limits import BodySizeLimitMiddleware

LIMIT = 1000


def make_client() -> TestClient:
    app = FastAPI()

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"size": len(await request.body())}

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    app.add_middleware(BodySizeLimitMiddleware, limit_bytes=lambda: LIMIT)
    return TestClient(app)


def test_small_body_passes() -> None:
    response = make_client().post("/echo", content=b"x" * LIMIT)

    assert response.status_code == 200
    assert response.json() == {"size": LIMIT}


def test_content_length_over_limit_is_rejected_before_reading() -> None:
    response = make_client().post("/echo", content=b"x" * (LIMIT + 1))

    assert response.status_code == 413
    assert "grande demais" in response.json()["detail"]


def test_streamed_body_without_content_length_is_cut_off() -> None:
    def chunks() -> Iterator[bytes]:
        for _ in range(5):
            yield b"x" * 400  # 2.000 bytes, em partes, sem Content-Length

    response = make_client().post("/echo", content=chunks())

    assert response.status_code == 413


def test_get_requests_are_not_affected() -> None:
    assert make_client().get("/ping").status_code == 200
