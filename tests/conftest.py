"""Fixtures compartilhadas pelos testes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

MONTHS_SEQUENCE = ["may", "jun", "jul", "aug", "oct", "nov", "dec", "mar", "apr", "may"]


def make_bank_like(n_per_month: int = 80, seed: int = 0) -> pd.DataFrame:
    """Dataset sintético com as mesmas colunas do Bank Marketing e algum sinal em `age`.

    Os meses seguem a ordem cronológica (mai/2008 ... mai/2009), como no CSV real.
    """
    rng = np.random.default_rng(seed)
    months = np.repeat(MONTHS_SEQUENCE, n_per_month)
    n = len(months)
    age = rng.integers(18, 90, n)
    # Probabilidade de "yes" cresce com a idade: há sinal para o modelo aprender.
    p_yes = 0.05 + 0.4 * (age - 18) / 72
    y = np.where(rng.random(n) < p_yes, "yes", "no")
    return pd.DataFrame(
        {
            "age": age,
            "job": rng.choice(["admin.", "services", "retired", "unknown"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["basic.4y", "high.school", "university.degree"], n),
            "default": rng.choice(["no", "unknown"], n),
            "housing": rng.choice(["no", "yes"], n),
            "loan": rng.choice(["no", "yes"], n),
            "contact": rng.choice(["telephone", "cellular"], n),
            "month": months,
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], n),
            "duration": rng.integers(0, 1000, n),
            "campaign": rng.integers(1, 10, n),
            "pdays": np.where(rng.random(n) < 0.9, 999, rng.integers(0, 20, n)),
            "previous": rng.integers(0, 3, n),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], n),
            "emp.var.rate": rng.normal(0, 1, n).round(1),
            "cons.price.idx": rng.normal(93, 0.5, n).round(3),
            "cons.conf.idx": rng.normal(-40, 3, n).round(1),
            "euribor3m": rng.normal(3, 1.5, n).round(3),
            "nr.employed": rng.normal(5150, 50, n).round(1),
            "y": y,
        }
    )


@pytest.fixture
def bank_like() -> pd.DataFrame:
    return make_bank_like()
