"""Testes da reconstrução do período (ano-mês) do Bank Marketing."""

from __future__ import annotations

import pandas as pd
import pytest

from datasentry.data.bank import (
    add_period_columns,
    prepare_features,
    split_reference_production,
)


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


def test_split_reference_production_respects_cutoff(bank_like: pd.DataFrame) -> None:
    df = add_period_columns(bank_like)

    reference, production = split_reference_production(df, reference_end="2008-12")

    assert reference["period"].max() <= "2008-12"
    assert production["period"].min() > "2008-12"
    assert len(reference) + len(production) == len(df)


def test_split_requires_period_column(bank_like: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="period"):
        split_reference_production(bank_like)


def test_split_rejects_cutoff_that_empties_a_side(bank_like: pd.DataFrame) -> None:
    df = add_period_columns(bank_like)

    with pytest.raises(ValueError, match="vazia"):
        split_reference_production(df, reference_end="2030-01")


def test_prepare_features_removes_leakage_and_target(bank_like: pd.DataFrame) -> None:
    x, y = prepare_features(add_period_columns(bank_like))

    for column in ("duration", "month", "y", "year", "month_num", "period"):
        assert column not in x.columns
    assert set(y.unique()) <= {0, 1}
    assert y.sum() == (bank_like["y"] == "yes").sum()


def test_prepare_features_turns_pdays_999_into_missing(bank_like: pd.DataFrame) -> None:
    x, _ = prepare_features(bank_like)

    assert x["pdays"].isna().sum() == (bank_like["pdays"] == 999).sum()
    assert (x["pdays"].dropna() != 999).all()


def test_prepare_features_does_not_modify_input(bank_like: pd.DataFrame) -> None:
    before = bank_like.copy()

    prepare_features(bank_like)

    pd.testing.assert_frame_equal(bank_like, before)
