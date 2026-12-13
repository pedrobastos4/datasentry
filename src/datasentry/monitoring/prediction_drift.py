"""Prediction drift: compara as probabilidades previstas na referência e no lote.

Não precisa de rótulos. Se o modelo passa a prever probabilidades muito
diferentes, algo mudou nos dados de entrada (ou na relação com o alvo); mas
prediction drift sozinho **não prova** que o modelo piorou.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from datasentry.monitoring.drift import numeric_bin_edges, numeric_psi, psi_null_quantile


@dataclass(frozen=True)
class PredictionDrift:
    psi: float
    ks_statistic: float
    ks_p_value: float
    mean_reference: float
    mean_current: float
    n_reference: int
    n_current: int
    n_bins: int

    def psi_null_quantile(self, quantile: float) -> float:
        """PSI que um lote deste tamanho só passa sem drift com prob. 1 - quantile."""
        return psi_null_quantile(quantile, self.n_bins, self.n_reference, self.n_current)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_prediction_drift(
    reference_proba: Any, current_proba: Any, bins: int = 10
) -> PredictionDrift:
    ref = np.asarray(reference_proba, dtype=float)
    cur = np.asarray(current_proba, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("As probabilidades de referência e do lote não podem ser vazias.")
    ks = stats.ks_2samp(ref, cur)
    ref_series = pd.Series(ref)
    return PredictionDrift(
        psi=numeric_psi(ref_series, pd.Series(cur), bins),
        ks_statistic=float(ks.statistic),
        ks_p_value=float(ks.pvalue),
        mean_reference=float(ref.mean()),
        mean_current=float(cur.mean()),
        n_reference=int(ref.size),
        n_current=int(cur.size),
        n_bins=int(numeric_bin_edges(ref_series, bins).size + 1),
    )
