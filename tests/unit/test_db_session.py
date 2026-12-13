"""Testes da criação de engine e sessões (sem PostgreSQL: SQLite em memória)."""

from __future__ import annotations

from sqlalchemy import text

from datasentry.db.session import get_engine, make_session_factory


def test_engine_is_created_once_per_url() -> None:
    assert get_engine("sqlite://") is get_engine("sqlite://")


def test_session_factory_opens_working_sessions() -> None:
    factory = make_session_factory(get_engine("sqlite://"))

    with factory() as session:
        assert session.execute(text("SELECT 1")).scalar() == 1
