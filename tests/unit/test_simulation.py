"""Testes da simulação de drift: efeito esperado e reprodutibilidade."""

from __future__ import annotations

import pandas as pd
import pytest

from datasentry.data.bank import prepare_features
from datasentry.monitoring.drift import detect_data_drift
from datasentry.monitoring.simulation import (
    concept_drift,
    inject_missing,
    permute_labels,
    prior_shift,
    scale_numeric,
    shift_categorical,
    shift_numeric,
)


def test_shift_numeric_moves_mean_and_is_reproducible(bank_like: pd.DataFrame) -> None:
    first, params = shift_numeric(bank_like, "age", shift_in_std=1.0, seed=3)
    second, _ = shift_numeric(bank_like, "age", shift_in_std=1.0, seed=3)

    pd.testing.assert_frame_equal(first, second)
    assert first["age"].mean() - bank_like["age"].mean() == pytest.approx(params["std_used"])
    assert params["seed"] == 3


def test_shift_numeric_partial_fraction(bank_like: pd.DataFrame) -> None:
    shifted, _ = shift_numeric(bank_like, "age", shift_in_std=1.0, seed=0, fraction=0.5)

    changed = (shifted["age"] != bank_like["age"]).mean()
    assert changed == pytest.approx(0.5, abs=0.05)


def test_scale_numeric_keeps_mean(bank_like: pd.DataFrame) -> None:
    scaled, _ = scale_numeric(bank_like, "age", factor=2.0, seed=0)

    assert scaled["age"].mean() == pytest.approx(bank_like["age"].mean())
    assert scaled["age"].std() == pytest.approx(2 * bank_like["age"].std())


def test_shift_categorical_reaches_target_share(bank_like: pd.DataFrame) -> None:
    shifted, params = shift_categorical(bank_like, "job", "retired", target_share=0.6, seed=1)

    assert (shifted["job"] == "retired").mean() == pytest.approx(0.6, abs=0.01)
    assert params["share_before"] < 0.6


def test_inject_missing_fraction(bank_like: pd.DataFrame) -> None:
    damaged, _ = inject_missing(bank_like, "job", fraction=0.3, seed=2)

    assert damaged["job"].isna().mean() == pytest.approx(0.3, abs=0.05)
    assert bank_like["job"].notna().all()  # entrada não muda


def test_prior_shift_changes_only_class_balance(bank_like: pd.DataFrame) -> None:
    x, y = prepare_features(bank_like)

    new_x, new_y, params = prior_shift(x, y, target_positive_rate=0.5, n=600, seed=4)

    assert new_y.mean() == pytest.approx(0.5, abs=0.01)
    assert len(new_x) == len(new_y) == 600
    assert params["positive_rate_before"] == pytest.approx(y.mean())


def test_permute_labels_keeps_prior_and_weakens_relationship(bank_like: pd.DataFrame) -> None:
    _, y = prepare_features(bank_like)

    same, _ = permute_labels(y, fraction=0.0, seed=1)
    permuted, params = permute_labels(y, fraction=1.0, seed=1)
    again, _ = permute_labels(y, fraction=1.0, seed=1)

    pd.testing.assert_series_equal(same, y)
    assert permuted.sum() == y.sum()  # mesma taxa de positivos
    assert (permuted != y).any()
    pd.testing.assert_series_equal(permuted, again)
    assert params["n_permuted"] == len(y)


def test_concept_drift_changes_labels_but_not_features(bank_like: pd.DataFrame) -> None:
    x, y = prepare_features(bank_like)
    old = x["age"] > 60

    new_y, params = concept_drift(x, y, mask=old, flip_fraction=1.0, seed=5)

    assert (new_y[old] == 1 - y[old]).all()
    assert (new_y[~old] == y[~old]).all()
    assert params["n_flipped"] == int(old.sum())
    # X não mudou: o data drift não tem como perceber.
    assert not any(r.drift_detected for r in detect_data_drift(x, x))
