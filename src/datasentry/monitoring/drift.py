"""Data drift por feature: compara a distribuição de cada coluna entre a
referência e um lote novo.

Para cada feature calculamos três coisas diferentes (detalhes em docs/methods.md):

- um **teste de hipótese** (KS para numéricas, qui-quadrado para categóricas),
  que responde "a diferença pode ser só acaso?". O p-valor é corrigido por
  Benjamini-Hochberg, porque testamos várias features ao mesmo tempo;
- um **tamanho do efeito** (Wasserstein normalizado ou V de Cramér), que
  responde "a diferença é grande?". Com amostras grandes, diferenças
  minúsculas ficam "significativas"; o tamanho do efeito evita alarmes por isso;
- o **PSI**, índice usado na indústria, comparável entre features numéricas e
  categóricas, usado nas regras de alerta.

Uma feature só é marcada com drift se o teste for significativo **e** o efeito
passar do mínimo configurado.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# Proporção mínima usada no PSI para evitar log(0) quando um bin fica vazio.
PSI_EPSILON = 1e-4
MISSING_CATEGORY = "__missing__"


@dataclass(frozen=True)
class DriftConfig:
    alpha: float = 0.05
    # Efeitos mínimos para considerar a diferença relevante na prática
    # (critérios em docs/methods.md; calibrados na Fase 3B).
    min_wasserstein: float = 0.1
    min_cramers_v: float = 0.1
    psi_bins: int = 10


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    kind: str  # "numeric" ou "categorical"
    test: str  # "ks" ou "chi2"
    statistic: float
    p_value: float
    p_value_adjusted: float
    effect_size_name: str  # "wasserstein_normalized" ou "cramers_v"
    effect_size: float
    psi: float
    missing_rate_reference: float
    missing_rate_current: float
    n_reference: int
    n_current: int
    drift_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- PSI


def psi_from_proportions(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI = soma de (atual - ref) * ln(atual / ref), sobre os mesmos bins."""
    ref = np.clip(np.asarray(reference, dtype=float), PSI_EPSILON, None)
    cur = np.clip(np.asarray(current, dtype=float), PSI_EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def numeric_bin_edges(reference: pd.Series, bins: int) -> np.ndarray:
    """Limites internos dos bins, calculados só com a referência.

    - Poucos valores distintos (até `bins`, ex.: `previous` = 0, 1, 2...): um
      bin por valor, com os limites nos pontos médios entre valores vizinhos.
    - Caso geral: quantis da referência (bins com contagens parecidas).
      Valores muito repetidos geram quantis iguais; `np.unique` junta esses
      limites. Os bins são fechados à direita, (a, b], para que um valor muito
      frequente no limite (ex.: muitos zeros) fique no próprio bin.
    """
    values = reference.dropna().to_numpy(dtype=float)
    if values.size == 0:
        return np.array([], dtype=float)
    distinct = np.unique(values)
    if distinct.size <= bins:
        midpoints: np.ndarray = (distinct[:-1] + distinct[1:]) / 2
        return midpoints
    quantiles = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    edges: np.ndarray = np.unique(quantiles)
    return edges


def numeric_bin_proportions(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Proporção de valores em cada bin; o último "bin" é o dos ausentes."""
    array = values.to_numpy(dtype=float)
    missing = np.isnan(array)
    positions = np.searchsorted(edges, array[~missing], side="left")
    counts = np.bincount(positions, minlength=edges.size + 1).astype(float)
    counts = np.append(counts, missing.sum())
    return counts / max(len(array), 1)


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = numeric_bin_edges(reference, bins)
    return psi_from_proportions(
        numeric_bin_proportions(reference, edges), numeric_bin_proportions(current, edges)
    )


def _category_counts(reference: pd.Series, current: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ref = reference.astype(object).where(reference.notna(), MISSING_CATEGORY).astype(str)
    cur = current.astype(object).where(current.notna(), MISSING_CATEGORY).astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    return ref_counts, cur_counts


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref_counts, cur_counts = _category_counts(reference, current)
    return psi_from_proportions(
        ref_counts / max(ref_counts.sum(), 1), cur_counts / max(cur_counts.sum(), 1)
    )


# ------------------------------------------------------------- testes e efeitos


def normalized_wasserstein(reference: np.ndarray, current: np.ndarray) -> float:
    """Distância de Wasserstein dividida pelo desvio padrão da referência.

    Lê-se como "quantos desvios padrão a distribuição se moveu". Se a
    referência for constante (desvio 0), devolve a distância sem normalizar.
    """
    distance = float(stats.wasserstein_distance(reference, current))
    std = float(np.std(reference, ddof=1)) if reference.size > 1 else 0.0
    return distance / std if std > 0 else distance


def _numeric_test(reference: pd.Series, current: pd.Series) -> tuple[float, float, float]:
    """Devolve (estatística KS, p-valor, Wasserstein normalizado), ignorando ausentes."""
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if ref.size < 2 or cur.size < 2:
        return 0.0, 1.0, 0.0
    ks = stats.ks_2samp(ref, cur)
    return float(ks.statistic), float(ks.pvalue), normalized_wasserstein(ref, cur)


def _categorical_test(reference: pd.Series, current: pd.Series) -> tuple[float, float, float]:
    """Devolve (qui-quadrado, p-valor, V de Cramér) da tabela referência × lote."""
    ref_counts, cur_counts = _category_counts(reference, current)
    table = np.vstack([ref_counts, cur_counts])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2 or (table.sum(axis=1) == 0).any():
        return 0.0, 1.0, 0.0
    chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
    return float(chi2), float(p_value), cramers_v


# ----------------------------------------------------------------- orquestração


def detect_data_drift(
    reference: pd.DataFrame, current: pd.DataFrame, config: DriftConfig | None = None
) -> list[FeatureDrift]:
    """Compara cada coluna da referência com a mesma coluna do lote atual."""
    config = config or DriftConfig()
    missing_columns = set(reference.columns) - set(current.columns)
    if missing_columns:
        raise ValueError(f"Colunas ausentes no lote atual: {sorted(missing_columns)}")
    if current.empty:
        raise ValueError("O lote atual está vazio.")

    raw: list[dict[str, Any]] = []
    for column in reference.columns:
        ref, cur = reference[column], current[column]
        if pd.api.types.is_numeric_dtype(ref):
            statistic, p_value, effect = _numeric_test(ref, cur)
            kind, test, effect_name = "numeric", "ks", "wasserstein_normalized"
            psi = numeric_psi(ref, cur, config.psi_bins)
            min_effect = config.min_wasserstein
        else:
            statistic, p_value, effect = _categorical_test(ref, cur)
            kind, test, effect_name = "categorical", "chi2", "cramers_v"
            psi = categorical_psi(ref, cur)
            min_effect = config.min_cramers_v
        raw.append(
            {
                "feature": column,
                "kind": kind,
                "test": test,
                "statistic": statistic,
                "p_value": p_value,
                "effect_size_name": effect_name,
                "effect_size": effect,
                "psi": psi,
                "missing_rate_reference": float(ref.isna().mean()),
                "missing_rate_current": float(cur.isna().mean()),
                "n_reference": len(ref),
                "n_current": len(cur),
                "min_effect": min_effect,
            }
        )

    # Benjamini-Hochberg: controla a proporção esperada de falsos positivos
    # entre as features marcadas, já que fazemos um teste por feature.
    adjusted = stats.false_discovery_control([r["p_value"] for r in raw], method="bh")
    results = []
    for item, p_adj in zip(raw, adjusted, strict=True):
        min_effect = item.pop("min_effect")
        drift = bool(p_adj < config.alpha and item["effect_size"] >= min_effect)
        results.append(FeatureDrift(**item, p_value_adjusted=float(p_adj), drift_detected=drift))
    return results
