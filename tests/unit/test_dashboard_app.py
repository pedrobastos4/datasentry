"""Teste de fumaça do app Streamlit: com a API fora do ar, ele avisa em vez de quebrar."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "src" / "datasentry" / "dashboard" / "app.py"


def test_app_shows_clear_error_when_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    # Porta onde nada escuta: a conexão é recusada na hora.
    monkeypatch.setenv("DATASENTRY_API_URL", "http://127.0.0.1:9")

    app = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not app.exception
    assert any("Não foi possível falar com a API" in e.value for e in app.error)
