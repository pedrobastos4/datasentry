"""Proteção contra requisições vindas de outros sites (CSRF) e DNS rebinding.

A API não tem login: foi feita para rodar na máquina local. Mesmo assim, uma
página maliciosa aberta no navegador consegue mandar um POST para
http://127.0.0.1:8000 (ex.: marcar todos os alertas como vistos). Duas regras:

1. O cabeçalho `Host` precisa estar em `allowed_hosts`. Isso barra o DNS
   rebinding (um domínio do atacante apontado para 127.0.0.1).
2. Em métodos que mudam dados (POST, PUT, PATCH, DELETE), se o navegador mandar
   `Origin`, o host de origem também precisa estar em `allowed_hosts`. Clientes
   fora do navegador (dashboard, scripts, curl) não mandam `Origin` e passam.

`"*"` em `allowed_hosts` desliga as duas checagens.
"""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def host_without_port(host: str) -> str:
    """'127.0.0.1:8000' -> '127.0.0.1'; '[::1]:8000' -> '::1'."""
    return urlsplit(f"//{host}").hostname or ""


class OriginCheckMiddleware:
    def __init__(self, app: ASGIApp, allowed_hosts: Callable[[], list[str]]) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        allowed = {host.lower() for host in self.allowed_hosts()}
        if "*" not in allowed:
            headers = {
                key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]
            }
            host = host_without_port(headers.get("host", "")).lower()
            if host not in allowed:
                await _refuse(400, "Host não permitido.")(scope, receive, send)
                return
            origin = headers.get("origin")
            if scope["method"] in UNSAFE_METHODS and origin is not None:
                origin_host = (urlsplit(origin).hostname or "").lower()
                if origin_host not in allowed:
                    await _refuse(403, "Origem não permitida.")(scope, receive, send)
                    return
        await self.app(scope, receive, send)


def _refuse(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail, "errors": []})
