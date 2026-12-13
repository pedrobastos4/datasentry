"""Simulação reproduzível de drift.

Cada função recebe dados, uma seed e parâmetros, e devolve uma cópia alterada
mais um dicionário com tudo o que foi feito (`params`), para registrar junto
com os resultados. Mesma entrada + mesma seed = mesma saída.

Tipos de mudança simulados (definições em docs/methods.md):

- **covariate shift** (data drift): muda a distribuição de X;
  `shift_numeric`, `scale_numeric`, `shift_categorical`, `inject_missing`;
- **prior shift** (label drift): muda a proporção das classes; `prior_shift`;
- **concept drift**: muda a relação entre X e y, sem mudar X; `permute_labels`
  (puro: mantém a taxa de positivos) e `concept_drift` (inverte rótulos num
  subgrupo, o que também muda a taxa de positivos).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

Params = dict[str, Any]


def shift_numeric(
    df: pd.DataFrame, column: str, shift_in_std: float, seed: int, fraction: float = 1.0
) -> tuple[pd.DataFrame, Params]:
    """Soma `shift_in_std` desvios padrão à coluna, numa fração aleatória das linhas."""
    rng = np.random.default_rng(seed)
    result = df.copy()
    std = float(df[column].std())
    mask = rng.random(len(df)) < fraction
    # pandas 3: gravar decimais numa coluna int dá erro (antes convertia em
    # silêncio). Convertemos para float explicitamente.
    result[column] = result[column].astype("float64")
    result.loc[mask, column] = df.loc[mask, column] + shift_in_std * std
    params = {"type": "shift_numeric", "column": column, "shift_in_std": shift_in_std}
    return result, {**params, "fraction": fraction, "std_used": std, "seed": seed}


def scale_numeric(
    df: pd.DataFrame, column: str, factor: float, seed: int
) -> tuple[pd.DataFrame, Params]:
    """Multiplica a dispersão da coluna por `factor`, mantendo a média."""
    result = df.copy()
    mean = float(df[column].mean())
    result[column] = mean + (df[column] - mean) * factor
    return result, {"type": "scale_numeric", "column": column, "factor": factor, "seed": seed}


def shift_categorical(
    df: pd.DataFrame, column: str, category: str, target_share: float, seed: int
) -> tuple[pd.DataFrame, Params]:
    """Troca valores aleatórios por `category` até ela ocupar `target_share` da coluna."""
    if not 0 <= target_share <= 1:
        raise ValueError("target_share precisa estar entre 0 e 1.")
    rng = np.random.default_rng(seed)
    result = df.copy()
    is_category = (df[column] == category).to_numpy()
    current_share = float(is_category.mean())
    others = np.flatnonzero(~is_category)
    n_to_change = max(int(round((target_share - current_share) * len(df))), 0)
    chosen = rng.choice(others, size=min(n_to_change, others.size), replace=False)
    result.loc[result.index[chosen], column] = category
    params = {"type": "shift_categorical", "column": column, "category": category}
    return result, {
        **params,
        "share_before": current_share,
        "target_share": target_share,
        "seed": seed,
    }


def inject_missing(
    df: pd.DataFrame, column: str, fraction: float, seed: int
) -> tuple[pd.DataFrame, Params]:
    """Apaga (vira NaN) uma fração aleatória da coluna, simulando falha na coleta."""
    rng = np.random.default_rng(seed)
    result = df.copy()
    mask = rng.random(len(df)) < fraction
    # Em colunas inteiras, o NaN faz o pandas converter para float.
    result[column] = result[column].where(~mask)
    return result, {"type": "inject_missing", "column": column, "fraction": fraction, "seed": seed}


def prior_shift(
    x: pd.DataFrame, y: pd.Series, target_positive_rate: float, n: int, seed: int
) -> tuple[pd.DataFrame, pd.Series, Params]:
    """Reamostra n linhas (com reposição) para que a taxa de positivos seja a pedida.

    Dentro de cada classe, X não muda: só a proporção das classes muda.
    """
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(y.to_numpy() == 1)
    negatives = np.flatnonzero(y.to_numpy() == 0)
    n_pos = int(round(target_positive_rate * n))
    rows = np.concatenate(
        [rng.choice(positives, n_pos, replace=True), rng.choice(negatives, n - n_pos, replace=True)]
    )
    rng.shuffle(rows)
    params = {"type": "prior_shift", "target_positive_rate": target_positive_rate, "n": n}
    return (
        x.iloc[rows].reset_index(drop=True),
        y.iloc[rows].reset_index(drop=True),
        {**params, "positive_rate_before": float(y.mean()), "seed": seed},
    )


def permute_labels(y: pd.Series, fraction: float, seed: int) -> tuple[pd.Series, Params]:
    """Concept drift "puro": embaralha os rótulos de uma fração das linhas.

    X não muda e a taxa de positivos também não (os rótulos só trocam de
    lugar), mas a relação entre X e y enfraquece: com fraction=1, o rótulo
    fica independente de X e o ROC-AUC esperado cai para 0,5.
    """
    rng = np.random.default_rng(seed)
    chosen = np.flatnonzero(rng.random(len(y)) < fraction)
    values = y.to_numpy().copy()
    values[chosen] = rng.permutation(values[chosen])
    params = {"type": "permute_labels", "fraction": fraction, "n_permuted": int(chosen.size)}
    return pd.Series(values, index=y.index, name=y.name), {**params, "seed": seed}


def concept_drift(
    x: pd.DataFrame, y: pd.Series, mask: pd.Series, flip_fraction: float, seed: int
) -> tuple[pd.Series, Params]:
    """Inverte o rótulo de uma fração das linhas de um subgrupo (`mask`).

    X fica igual: os detectores de data drift não veem nada. Atenção: inverter
    rótulos também muda a taxa de positivos do subgrupo (é concept drift
    misturado com prior shift); para concept drift puro, use `permute_labels`.
    """
    rng = np.random.default_rng(seed)
    flip = mask.to_numpy() & (rng.random(len(y)) < flip_fraction)
    new_y = y.copy()
    new_y[flip] = 1 - y[flip]
    return new_y, {
        "type": "concept_drift",
        "flip_fraction": flip_fraction,
        "subgroup_size": int(mask.sum()),
        "n_flipped": int(flip.sum()),
        "seed": seed,
    }
