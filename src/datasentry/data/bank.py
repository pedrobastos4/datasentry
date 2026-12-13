"""Leitura do Bank Marketing e reconstrução do período (ano-mês) de cada linha.

O CSV tem o mês do contato (`month`), mas não o ano. As linhas estão em ordem
cronológica (mai/2008 a nov/2010, segundo a documentação da UCI); então, cada
vez que o mês "volta" (por exemplo, de dez para mar), começa um ano novo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from datasentry.data.download import DEFAULT_OUTPUT

FIRST_YEAR = 2008
MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
MONTH_TO_NUMBER = {name: number for number, name in enumerate(MONTHS, start=1)}

TARGET_COLUMN = "y"
POSITIVE_LABEL = "yes"
NEGATIVE_LABEL = "no"
# Colunas fora das features (motivos em docs/decisions.md):
# - duration: só é conhecida depois da ligação (vazamento de dados);
# - month: funciona como "relógio" e, na produção, aparecem meses (mar, abr)
#   que não existem na referência.
EXCLUDED_FEATURES = ("duration", "month")
PERIOD_COLUMNS = ("year", "month_num", "period")
PDAYS_NEVER_CONTACTED = 999
# Último mês da referência. Escolha e números em docs/decisions.md (D2).
DEFAULT_REFERENCE_END = "2009-06"


def load_bank_marketing(path: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    """Lê o CSV original (separador `;`) sem alterar nenhuma coluna."""
    return pd.read_csv(path, sep=";")


def add_period_columns(df: pd.DataFrame, first_year: int = FIRST_YEAR) -> pd.DataFrame:
    """Devolve uma cópia com `year`, `month_num` e `period` (ex.: "2008-05").

    Supõe que as linhas estão em ordem cronológica. Levanta ValueError se
    aparecer um mês desconhecido.
    """
    month_num = df["month"].map(MONTH_TO_NUMBER)
    if month_num.isna().any():
        unknown = sorted(df.loc[month_num.isna(), "month"].astype(str).unique())
        raise ValueError(f"Meses desconhecidos na coluna 'month': {unknown}")

    month_num = month_num.astype("int64")
    # Uma "virada de ano" é quando o mês diminui em relação à linha anterior.
    year = first_year + (month_num.diff() < 0).cumsum()

    result = df.copy()
    result["year"] = year.astype("int64")
    result["month_num"] = month_num
    result["period"] = (
        result["year"].astype(str) + "-" + result["month_num"].astype(str).str.zfill(2)
    )
    return result


def split_reference_production(
    df: pd.DataFrame, reference_end: str = DEFAULT_REFERENCE_END
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa por período: referência (até `reference_end`, inclusive) e produção (depois).

    Precisa da coluna `period` (ver `add_period_columns`). As duas partes nunca
    se misturam: o modelo é treinado só na referência.
    """
    if "period" not in df.columns:
        raise ValueError("Coluna 'period' ausente: chame add_period_columns antes.")
    is_reference = df["period"] <= reference_end
    reference, production = df[is_reference], df[~is_reference]
    if reference.empty or production.empty:
        raise ValueError(f"Corte '{reference_end}' deixa a referência ou a produção vazia.")
    return reference, production


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X (features) e y (1 = aderiu, 0 = não aderiu).

    Transformações sem ajuste (não "aprendem" nada dos dados, então não há
    risco de vazamento): remove as colunas excluídas e troca o código
    `pdays = 999` por ausente (NaN), porque 999 não é um número de dias.
    """
    y = (df[TARGET_COLUMN] == POSITIVE_LABEL).astype("int64")
    return prepare_inputs(df), y


def prepare_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Só as features (X); funciona também em lotes sem a coluna do alvo."""
    to_drop = [TARGET_COLUMN, *EXCLUDED_FEATURES, *PERIOD_COLUMNS]
    features = df.drop(columns=[c for c in to_drop if c in df.columns])
    features["pdays"] = features["pdays"].where(features["pdays"] != PDAYS_NEVER_CONTACTED)
    return features
