"""Testes da reconstrução do período (ano-mês) do Bank Marketing."""

from __future__ import annotations

import pandas as pd
import pytest

from datasentry.data.bank import add_period_columns


def test_year_increments_when_month_wraps() -> None:
    df = pd.DataFrame({"month": ["may", "may", "dec", "mar", "nov", "mar"]})

    result = add_period_columns(df)

    assert result["year"].tolist() == [2008, 2008, 2008, 2009, 2009, 2010]
    assert result["period"].tolist() == [
        "2008-05",
        "2008-05",
        "2008-12",
        "2009-03",
        "2009-11",
        "2010-03",
    ]


def test_original_dataframe_is_not_modified() -> None:
    df = pd.DataFrame({"month": ["may", "jun"]})

    add_period_columns(df)

    assert list(df.columns) == ["month"]


def test_unknown_month_raises_clear_error() -> None:
    df = pd.DataFrame({"month": ["may", "maio"]})

    with pytest.raises(ValueError, match="maio"):
        add_period_columns(df)


def test_periods_are_sorted_like_the_rows() -> None:
    df = pd.DataFrame({"month": ["oct", "nov", "dec", "jan", "feb"]})

    result = add_period_columns(df)

    assert result["period"].is_monotonic_increasing
