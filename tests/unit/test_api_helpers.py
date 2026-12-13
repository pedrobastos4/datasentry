"""Testes das partes da API que não precisam de banco."""

from __future__ import annotations

import math

import numpy as np

from datasentry.api.serialization import finite_or_none, to_jsonable
from datasentry.api.service import SMALL_BATCH_ROWS, batch_warnings


def test_to_jsonable_converts_numpy_and_non_finite_values() -> None:
    value = {
        "a": np.float64(0.5),
        "b": np.int64(3),
        "c": [np.nan, np.inf, 1.0],
        "d": np.bool_(True),
        "e": (1, "x"),
        1: None,
    }

    result = to_jsonable(value)

    assert result == {"a": 0.5, "b": 3, "c": [None, None, 1.0], "d": True, "e": [1, "x"], "1": None}
    assert type(result["b"]) is int
    assert type(result["d"]) is bool


def test_finite_or_none() -> None:
    assert finite_or_none(None) is None
    assert finite_or_none(float("nan")) is None
    assert finite_or_none(-math.inf) is None
    assert finite_or_none(np.float32(0.25)) == 0.25


def test_batch_warnings() -> None:
    assert batch_warnings(SMALL_BATCH_ROWS, [], has_labels=True) == []

    warnings = batch_warnings(100, ["duration"], has_labels=False)

    assert len(warnings) == 3
    assert "100 linhas" in warnings[0]
    assert "duration" in warnings[1]
    assert "sem rótulos" in warnings[2]
