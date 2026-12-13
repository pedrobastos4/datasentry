"""Configuração da aplicação, lida de variáveis de ambiente (e do arquivo .env).

Por que pydantic-settings: as credenciais nunca ficam no código. Cada campo
abaixo vira a variável de ambiente `DATASENTRY_<NOME>` (ex.:
`DATASENTRY_DATABASE_URL`), com validação de tipo. Os valores de exemplo
estão em `.env.example`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DATASENTRY_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = Field(description="URL do PostgreSQL (driver psycopg).")
    artifacts_dir: Path = Path("artifacts") / "bank_marketing"
    alerts_path: Path = Path("configs") / "alerts.yaml"
    max_upload_mb: float = Field(default=10, gt=0)
    # Hosts aceitos no cabeçalho Host/Origin (proteção contra CSRF e DNS rebinding).
    # No .env é uma lista JSON: DATASENTRY_ALLOWED_HOSTS=["127.0.0.1","localhost","api"]
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    """Lê a configuração uma vez e reaproveita (a API chama isso a cada requisição)."""
    return Settings()  # type: ignore[call-arg]  # database_url vem do ambiente
