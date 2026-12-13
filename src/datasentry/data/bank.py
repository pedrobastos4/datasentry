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

# Colunas que precisam de atenção (ver data/README.md e docs/PLANNING.md).
LEAKAGE_COLUMN = "duration"
TARGET_COLUMN = "y"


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
