"""Aplicação FastAPI.

Rodar (na pasta do projeto, com o Postgres no ar e as migrations aplicadas):

    python -m uvicorn datasentry.api.main:app --reload

Documentação interativa: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from datasentry import __version__
from datasentry.api.limits import MULTIPART_OVERHEAD_BYTES, BodySizeLimitMiddleware
from datasentry.api.origin import OriginCheckMiddleware
from datasentry.api.routes import router
from datasentry.api.service import NotFoundError
from datasentry.config import Settings, get_settings
from datasentry.data.validation import UploadValidationError
from datasentry.monitoring.alerts import AlertConfigError


def create_app(settings: Callable[[], Settings] = get_settings) -> FastAPI:
    """Monta a API. `settings` é lido a cada requisição (os testes trocam por outro)."""
    app = FastAPI(
        title="DataSentry API",
        version=__version__,
        description=(
            "Monitoramento de modelos de ML em produção: data drift, prediction drift "
            "e degradação de performance (só com rótulos reais)."
        ),
    )
    app.include_router(router)
    # O último adicionado roda primeiro: Host/Origin, depois o limite de tamanho.
    app.add_middleware(
        BodySizeLimitMiddleware,
        limit_bytes=lambda: settings().max_upload_bytes + MULTIPART_OVERHEAD_BYTES,
    )
    app.add_middleware(OriginCheckMiddleware, allowed_hosts=lambda: settings().allowed_hosts)

    @app.exception_handler(UploadValidationError)
    def upload_error(_: Request, exc: UploadValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"detail": exc.message, "errors": exc.errors}
        )

    @app.exception_handler(NotFoundError)
    def not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(AlertConfigError)
    def bad_alert_config(_: Request, exc: AlertConfigError) -> JSONResponse:
        # Erro de configuração do servidor, não do cliente.
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Configuração de alertas inválida: {exc}"},
        )

    return app


app = create_app()
