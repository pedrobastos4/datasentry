"""Testes da escolha de lote pela URL (?lote=<id>)."""

from __future__ import annotations

import pytest

from datasentry.dashboard.state import batch_from_query

IDS = [3, 5, 8]


@pytest.mark.parametrize(
    ("raw", "applied", "expected"),
    [
        ("5", None, 5),  # link aberto agora: vale o lote da URL
        ("5", "5", None),  # já aplicado: o seletor manda
        ("99", None, None),  # lote de outro modelo ou apagado
        ("abc", None, None),
        (None, None, None),
    ],
)
def test_batch_from_query(raw: str | None, applied: str | None, expected: int | None) -> None:
    assert batch_from_query(raw, applied, IDS) == expected
