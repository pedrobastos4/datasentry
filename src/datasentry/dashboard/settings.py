"""Configuração do dashboard: só o endereço da API (o dashboard não acessa o banco)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class DashboardSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DATASENTRY_", env_file=".env", extra="ignore")
    api_url: str = "http://127.0.0.1:8000"
