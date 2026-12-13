"""Limite de tamanho do corpo da requisição, aplicado antes de o FastAPI ler o upload.

Por que um middleware: o FastAPI (Starlette) lê o formulário inteiro para um
arquivo temporário antes de a rota rodar. Checar o tamanho só na rota deixaria
um upload de vários GB encher o disco antes de ser recusado.

Duas proteções:
- `Content-Length` acima do limite: 413 na hora, sem ler nada.
- Sem `Content-Length` (envio em partes): conta os bytes recebidos e, ao passar
  do limite, interrompe a leitura e responde 413.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Sobra para o "envelope" multipart (cabeçalhos das partes, campo label).
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class _BodyTooLargeError(Exception):
    pass


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, limit_bytes: Callable[[], int]) -> None:
        self.app = app
        self.limit_bytes = limit_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.limit_bytes()
        content_length = dict(scope["headers"]).get(b"content-length")
        if content_length is not None and content_length.isdigit() and int(content_length) > limit:
            await _too_large(limit)(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLargeError
            return message

        async def guarded_send(message: Message) -> None:
            # O FastAPI transforma o erro de leitura num 400 genérico; essa
            # resposta é descartada e trocada pelo 413 abaixo.
            if not exceeded:
                await send(message)

        with contextlib.suppress(_BodyTooLargeError):
            await self.app(scope, limited_receive, guarded_send)
        if exceeded:
            await _too_large(limit)(scope, receive, send)


def _too_large(limit: int) -> JSONResponse:
    return JSONResponse(
        status_code=413,
        content={
            "detail": f"Requisição grande demais (limite: {limit / 1024 / 1024:.1f} MB).",
            "errors": [],
        },
    )
