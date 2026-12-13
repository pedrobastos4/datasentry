"""Conexão com o banco: engine (pool de conexões) e sessões.

A engine é criada uma vez por URL. Cada requisição da API abre uma sessão
(`get_session`), e ela é fechada no fim, com ou sem erro.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from datasentry.config import get_settings


@lru_cache
def get_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_settings().database_url
    # pool_pre_ping: testa a conexão antes de usar (evita erro depois que o
    # Postgres reinicia).
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """Dependência do FastAPI: uma sessão por requisição."""
    with make_session_factory(get_engine())() as session:
        yield session
