"""Cliente HTTP da API do DataSentry.

O dashboard só acessa os dados por aqui. Isso mantém uma única porta de
entrada (a API valida tudo) e permite testar o cliente sem servidor, trocando
o `transport` por um falso (`httpx2.MockTransport`).
"""

from __future__ import annotations

from typing import Any

import httpx2

DEFAULT_TIMEOUT_SECONDS = 60.0  # o upload roda o monitoramento na requisição


class ApiUnavailableError(RuntimeError):
    """A API não respondeu (fora do ar, porta errada, tempo esgotado)."""


class ApiError(RuntimeError):
    """A API respondeu com erro (4xx/5xx). `errors` traz os detalhes de validação."""

    def __init__(self, status_code: int, detail: str, errors: list[str] | None = None):
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.errors = errors or []


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx2.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------ requisições

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx2.TransportError as exc:
            raise ApiUnavailableError(
                f"Não foi possível falar com a API em {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            detail, errors = _error_details(response)
            raise ApiError(response.status_code, detail, errors)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # ------------------------------------------------------------------ rotas

    def health(self) -> dict[str, Any]:
        try:
            result: dict[str, Any] = self._request("GET", "/health")
        except ApiError as exc:  # 503: API no ar, banco fora
            return {"status": "degraded", "database": "unavailable", "detail": exc.detail}
        return result

    def sync_models(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("POST", "/models/sync")
        return result

    def list_models(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("GET", "/models")
        return result

    def list_batches(self, model_id: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("GET", f"/models/{model_id}/batches")
        return result

    def get_batch(self, batch_id: int) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", f"/batches/{batch_id}")
        return result

    def get_report(self, batch_id: int) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", f"/batches/{batch_id}/report")
        return result

    def upload_batch(
        self, model_id: int, filename: str, content: bytes, label: str | None = None
    ) -> dict[str, Any]:
        data = {"label": label} if label else {}
        result: dict[str, Any] = self._request(
            "POST",
            f"/models/{model_id}/batches",
            files={"file": (filename, content, "text/csv")},
            data=data,
        )
        return result

    def delete_batch(self, batch_id: int) -> None:
        self._request("DELETE", f"/batches/{batch_id}")

    def list_alerts(
        self,
        *,
        model_id: int | None = None,
        severity: str | None = None,
        acknowledged: bool | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if model_id is not None:
            params["model_id"] = model_id
        if severity is not None:
            params["severity"] = severity
        if acknowledged is not None:
            params["acknowledged"] = str(acknowledged).lower()
        result: list[dict[str, Any]] = self._request("GET", "/alerts", params=params)
        return result

    def count_alerts(
        self, *, model_id: int | None = None, acknowledged: bool | None = None
    ) -> dict[str, int]:
        params: dict[str, Any] = {}
        if model_id is not None:
            params["model_id"] = model_id
        if acknowledged is not None:
            params["acknowledged"] = str(acknowledged).lower()
        result: dict[str, int] = self._request("GET", "/alerts/counts", params=params)
        return result

    def list_alert_rules(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request("GET", "/alert-rules")
        return result

    def acknowledge_alert(self, alert_id: int) -> dict[str, Any]:
        result: dict[str, Any] = self._request("POST", f"/alerts/{alert_id}/acknowledge")
        return result


def _error_details(response: httpx2.Response) -> tuple[str, list[str]]:
    try:
        body = response.json()
    except ValueError:
        return response.text or response.reason_phrase, []
    detail = body.get("detail", response.reason_phrase) if isinstance(body, dict) else body
    if isinstance(detail, list):  # erro de validação do próprio FastAPI
        messages = [f"{'.'.join(map(str, d.get('loc', [])))}: {d.get('msg')}" for d in detail]
        return "Requisição inválida.", messages
    errors = body.get("errors", []) if isinstance(body, dict) else []
    return str(detail), [str(e) for e in errors]
