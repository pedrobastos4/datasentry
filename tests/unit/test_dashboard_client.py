"""Testes do cliente HTTP do dashboard, com uma API falsa (sem servidor)."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx2
import pytest

from datasentry.dashboard.client import ApiClient, ApiError, ApiUnavailableError

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_client(handler: Handler) -> ApiClient:
    return ApiClient("http://api.test/", transport=httpx2.MockTransport(handler))


def test_returns_json_and_strips_trailing_slash() -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        return httpx2.Response(200, json=[{"id": 1}])

    assert make_client(handler).list_models() == [{"id": 1}]
    assert seen == ["http://api.test/models"]


def test_upload_error_keeps_detail_and_errors() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert b'filename="lote.csv"' in request.content
        assert b"2009-07" in request.content  # o rótulo vai no formulário
        body = {"detail": "Formato errado.", "errors": ["Colunas ausentes: ['age']."]}
        return httpx2.Response(422, json=body)

    with pytest.raises(ApiError) as info:
        make_client(handler).upload_batch(1, "lote.csv", b"a;b\n1;2\n", label="2009-07")

    assert info.value.status_code == 422
    assert info.value.detail == "Formato errado."
    assert info.value.errors == ["Colunas ausentes: ['age']."]


def test_fastapi_validation_errors_are_readable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        detail = [{"loc": ["query", "severity"], "msg": "Input should be 'warning'"}]
        return httpx2.Response(422, json={"detail": detail})

    with pytest.raises(ApiError) as info:
        make_client(handler).list_alerts(severity="info")

    assert info.value.errors == ["query.severity: Input should be 'warning'"]


def test_non_json_error_body() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, text="Bad gateway")

    with pytest.raises(ApiError, match="Bad gateway"):
        make_client(handler).list_models()


def test_connection_failure_becomes_api_unavailable() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(ApiUnavailableError, match="api.test"):
        make_client(handler).health()


def test_health_reports_database_down_instead_of_raising() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, json={"detail": "banco fora"})

    assert make_client(handler).health()["database"] == "unavailable"


def test_alert_filters_become_query_params() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert dict(request.url.params) == {
            "limit": "500",
            "model_id": "3",
            "severity": "critical",
            "acknowledged": "false",
        }
        return httpx2.Response(200, json=[])

    assert (
        make_client(handler).list_alerts(model_id=3, severity="critical", acknowledged=False) == []
    )


def test_delete_returns_none_on_204() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "DELETE"
        return httpx2.Response(204)

    make_client(handler).delete_batch(5)  # não levanta erro


def test_other_routes_hit_expected_paths() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append((request.method, request.url.path))
        return httpx2.Response(200, content=json.dumps({}).encode())

    api = make_client(handler)
    api.sync_models()
    api.list_batches(2)
    api.get_batch(7)
    api.get_report(7)
    api.list_alert_rules()
    api.count_alerts(model_id=2, acknowledged=False)
    api.acknowledge_alert(9)
    api.close()

    assert calls == [
        ("POST", "/models/sync"),
        ("GET", "/models/2/batches"),
        ("GET", "/batches/7"),
        ("GET", "/batches/7/report"),
        ("GET", "/alert-rules"),
        ("GET", "/alerts/counts"),
        ("POST", "/alerts/9/acknowledge"),
    ]
