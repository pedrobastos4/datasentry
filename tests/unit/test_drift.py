"""Testes do data drift (KS, Wasserstein, qui-quadrado, V de Cramér, PSI, BH)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datasentry.monitoring.drift import (
    DriftConfig,
    FeatureDrift,
    categorical_psi,
    detect_data_drift,
    normalized_wasserstein,
    numeric_psi,
    psi_from_proportions,
    psi_null_quantile,
)


@pytest.fixture
def reference() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 5000
    return pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "job": rng.choice(["admin.", "services", "retired"], n, p=[0.5, 0.3, 0.2]),
        }
    )


def sample_like(
    n: int, seed: int, age_mean: float = 40, job_p: list[float] | None = None
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.normal(age_mean, 10, n),
            "job": rng.choice(["admin.", "services", "retired"], n, p=job_p or [0.5, 0.3, 0.2]),
        }
    )


def by_feature(results: list[FeatureDrift]) -> dict[str, FeatureDrift]:
    return {r.feature: r for r in results}


def test_psi_is_zero_for_identical_distributions() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert psi_from_proportions(p, p) == pytest.approx(0.0)


def test_psi_known_value() -> None:
    # (0.6-0.5)*ln(0.6/0.5) + (0.4-0.5)*ln(0.4/0.5)
    expected = 0.1 * np.log(1.2) + (-0.1) * np.log(0.8)
    assert psi_from_proportions(np.array([0.5, 0.5]), np.array([0.6, 0.4])) == pytest.approx(
        expected
    )


def test_psi_handles_empty_bins_without_infinity() -> None:
    value = psi_from_proportions(np.array([1.0, 0.0]), np.array([0.5, 0.5]))
    assert np.isfinite(value)


def test_numeric_psi_grows_with_shift(reference: pd.DataFrame) -> None:
    small = numeric_psi(reference["age"], sample_like(2000, 1, age_mean=42)["age"])
    large = numeric_psi(reference["age"], sample_like(2000, 1, age_mean=50)["age"])
    assert small < large
    assert large > 0.25


def test_numeric_psi_counts_missing_as_own_bin() -> None:
    ref = pd.Series([1.0, 2.0, 3.0, 4.0] * 50)
    cur = pd.Series([1.0, 2.0, np.nan, np.nan] * 50)
    assert numeric_psi(ref, cur) > 0.25


def test_numeric_psi_on_discrete_column_with_many_zeros() -> None:
    # Como `previous`: quase tudo 0 na referência. Quantis colapsariam num só bin.
    ref = pd.Series([0] * 900 + [1] * 80 + [2] * 20)
    cur = pd.Series([0] * 500 + [1] * 300 + [2] * 200)

    assert numeric_psi(ref, cur) > 0.25
    assert numeric_psi(ref, ref) == pytest.approx(0.0)


def test_numeric_psi_separates_heavy_value_at_lower_edge() -> None:
    # Variável contínua com 70% de zeros: o zero precisa ficar num bin próprio.
    rng = np.random.default_rng(0)
    ref = pd.Series(np.where(rng.random(5000) < 0.7, 0.0, rng.exponential(5, 5000)))
    cur = pd.Series(np.where(rng.random(5000) < 0.2, 0.0, rng.exponential(5, 5000)))

    assert numeric_psi(ref, cur) > 0.25


def test_categorical_psi_handles_new_category() -> None:
    ref = pd.Series(["a", "b"] * 100)
    cur = pd.Series(["a", "c"] * 100)
    assert categorical_psi(ref, cur) > 0.25


def test_normalized_wasserstein_reads_as_standard_deviations() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 2, 20000)
    assert normalized_wasserstein(ref, ref + 1.0) == pytest.approx(0.5, abs=0.01)


def test_no_drift_on_sample_from_same_distribution(reference: pd.DataFrame) -> None:
    results = by_feature(detect_data_drift(reference, sample_like(1000, seed=7)))

    assert not results["age"].drift_detected
    assert not results["job"].drift_detected
    assert results["age"].psi < 0.1


def test_detects_numeric_and_categorical_drift(reference: pd.DataFrame) -> None:
    current = sample_like(1000, seed=7, age_mean=48, job_p=[0.2, 0.3, 0.5])

    results = by_feature(detect_data_drift(reference, current))

    assert results["age"].drift_detected
    assert results["age"].test == "ks"
    assert results["age"].effect_size_name == "wasserstein_normalized"
    assert results["job"].drift_detected
    assert results["job"].test == "chi2"
    assert results["job"].effect_size_name == "cramers_v"


def test_tiny_effect_is_not_drift_even_if_significant(reference: pd.DataFrame) -> None:
    # Amostra enorme + deslocamento minúsculo: p-valor pequeno, efeito irrelevante.
    big_ref = sample_like(200_000, seed=1)
    current = sample_like(200_000, seed=2, age_mean=40.3)

    age = by_feature(detect_data_drift(big_ref, current))["age"]

    assert age.p_value_adjusted < 0.05
    assert age.effect_size < DriftConfig().min_wasserstein
    assert not age.drift_detected


def test_benjamini_hochberg_never_lowers_p_values(reference: pd.DataFrame) -> None:
    current = sample_like(300, seed=3, age_mean=41)

    for result in detect_data_drift(reference, current):
        assert result.p_value_adjusted >= result.p_value


def test_detects_increase_in_missing_values_of_numeric_column(reference: pd.DataFrame) -> None:
    current = sample_like(1000, seed=7)
    current.loc[current.index[:300], "age"] = np.nan  # 30% de ausentes, sem mudar o resto

    age = by_feature(detect_data_drift(reference, current))["age"]

    assert age.missing_rate_current == pytest.approx(0.3)
    assert age.missing_p_value_adjusted is not None
    assert age.missing_p_value_adjusted < 0.05
    assert age.drift_detected


def test_missing_test_is_only_for_numeric_columns(reference: pd.DataFrame) -> None:
    results = by_feature(detect_data_drift(reference, sample_like(500, seed=1)))

    assert results["age"].missing_p_value_adjusted is not None
    assert results["job"].missing_p_value_adjusted is None


def test_constant_reference_column_does_not_crash() -> None:
    ref = pd.DataFrame({"rate": [1.1] * 100})
    cur = pd.DataFrame({"rate": [1.1] * 50})

    result = detect_data_drift(ref, cur)[0]

    assert not result.drift_detected
    assert result.effect_size == pytest.approx(0.0)


def test_missing_column_in_current_batch_raises(reference: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="age"):
        detect_data_drift(reference, reference[["job"]])


def test_empty_current_batch_raises(reference: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="vazio"):
        detect_data_drift(reference, reference.iloc[:0])


def test_psi_null_quantile_matches_simulated_no_drift_batches() -> None:
    # Sem drift, ~5% dos lotes devem passar do percentil 95 teórico.
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    threshold = psi_null_quantile(0.95, n_bins=10, n_reference=5000, n_current=200)
    exceed = [numeric_psi(ref, pd.Series(rng.normal(0, 1, 200))) > threshold for _ in range(400)]

    assert 0.02 <= np.mean(exceed) <= 0.09


def test_psi_null_quantile_shrinks_with_batch_size() -> None:
    small = psi_null_quantile(0.95, 10, 7000, 100)
    large = psi_null_quantile(0.95, 10, 7000, 2000)

    assert small > 0.10 > large
