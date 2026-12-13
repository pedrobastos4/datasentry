"""Validação de uploads de CSV, comparação de schema e perfil do lote.

Funções puras: recebem bytes/DataFrames e devolvem resultados ou levantam
`UploadValidationError` com mensagens claras (a API transforma isso em 4xx).
"""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from datasentry.data.bank import NEGATIVE_LABEL, POSITIVE_LABEL, TARGET_COLUMN

NUMERIC = "numeric"
CATEGORICAL = "categorical"
VALID_TARGET_VALUES = {POSITIVE_LABEL, NEGATIVE_LABEL}
SUPPORTED_SEPARATORS = ";,"
MAX_EXAMPLES = 3


class UploadValidationError(ValueError):
    """O upload é inválido. `errors` traz um item por problema encontrado."""

    def __init__(self, message: str, errors: list[str] | None = None, status_code: int = 422):
        super().__init__(message)
        self.message = message
        self.errors = errors or []
        self.status_code = status_code


# --------------------------------------------------------------- leitura do CSV


def read_csv_upload(content: bytes, max_bytes: int) -> pd.DataFrame:
    """Lê o CSV enviado, detectando o separador (`;` como no dataset original, ou `,`)."""
    if len(content) > max_bytes:
        raise UploadValidationError(
            f"Arquivo grande demais: {len(content) / 1024 / 1024:.1f} MB "
            f"(limite: {max_bytes / 1024 / 1024:.1f} MB).",
            status_code=413,
        )
    if not content.strip():
        raise UploadValidationError("O arquivo está vazio.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadValidationError("O arquivo precisa estar em UTF-8.") from exc

    # Primeira linha não vazia (o pandas também pula linhas em branco no início).
    header = next(line for line in text.splitlines() if line.strip())
    try:
        separator = csv.Sniffer().sniff(header, delimiters=SUPPORTED_SEPARATORS).delimiter
    except csv.Error:
        separator = ";" if header.count(";") >= header.count(",") else ","
    # O pandas renomeia colunas repetidas sozinho (age, age.1); por isso a
    # checagem é feita no cabeçalho, antes da leitura.
    names = next(csv.reader([header], delimiter=separator))
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise UploadValidationError(f"Colunas repetidas no cabeçalho: {repeated}.")
    try:
        df = pd.read_csv(io.StringIO(text), sep=separator)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise UploadValidationError(f"CSV inválido: {exc}") from exc
    if df.empty:
        raise UploadValidationError("O CSV tem cabeçalho, mas nenhuma linha de dados.")
    return df


# ------------------------------------------------------------ schema do modelo


@dataclass(frozen=True)
class SchemaComparison:
    missing_columns: list[str]
    extra_columns: list[str]
    type_mismatches: dict[str, str]
    has_target: bool
    target_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing_columns or self.type_mismatches or self.target_errors)

    def error_messages(self) -> list[str]:
        messages = []
        if self.missing_columns:
            messages.append(f"Colunas obrigatórias ausentes: {self.missing_columns}.")
        for column, problem in self.type_mismatches.items():
            messages.append(f"Coluna '{column}': {problem}")
        messages.extend(self.target_errors)
        return messages

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def expected_schema(reference: pd.DataFrame, features: list[str]) -> dict[str, str]:
    """Tipo esperado de cada feature, a partir da amostra de referência do modelo."""
    return {
        column: NUMERIC if pd.api.types.is_numeric_dtype(reference[column]) else CATEGORICAL
        for column in features
    }


def _non_numeric_examples(series: pd.Series) -> list[str]:
    converted = pd.to_numeric(series, errors="coerce")
    bad = series[converted.isna() & series.notna()]
    return [str(v) for v in bad.unique()[:MAX_EXAMPLES]]


def compare_schema(expected: dict[str, str], df: pd.DataFrame) -> SchemaComparison:
    """Compara as colunas e os tipos do lote com o que o modelo espera."""
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected and c != TARGET_COLUMN]
    mismatches: dict[str, str] = {}
    for column, kind in expected.items():
        if column not in df.columns or df[column].isna().all():
            continue
        if kind == NUMERIC and not pd.api.types.is_numeric_dtype(df[column]):
            examples = _non_numeric_examples(df[column])
            if examples:
                mismatches[column] = f"esperado numérico, mas há valores como {examples}."
        elif kind == CATEGORICAL and pd.api.types.is_numeric_dtype(df[column]):
            mismatches[column] = "esperado texto (categoria), mas a coluna só tem números."

    has_target = TARGET_COLUMN in df.columns and bool(df[TARGET_COLUMN].notna().any())
    target_errors = []
    if has_target:
        invalid = set(df[TARGET_COLUMN].dropna().astype(str)) - VALID_TARGET_VALUES
        if invalid:
            examples = sorted(invalid)[:MAX_EXAMPLES]
            target_errors.append(
                f"Coluna '{TARGET_COLUMN}' só aceita {sorted(VALID_TARGET_VALUES)} "
                f"(ou vazio); encontrado {examples}."
            )
    return SchemaComparison(missing, extra, mismatches, has_target, target_errors)


def coerce_to_schema(expected: dict[str, str], df: pd.DataFrame) -> pd.DataFrame:
    """Converte as colunas numéricas (ex.: lidas como texto por causa de vazios)."""
    result = df.copy()
    for column, kind in expected.items():
        if kind == NUMERIC:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


# ------------------------------------------------------------------ perfil


def profile_dataframe(df: pd.DataFrame, top_categories: int = 5) -> dict[str, Any]:
    """Resumo do lote: tamanho, duplicatas e, por coluna, ausentes e estatísticas."""
    columns = []
    for name in df.columns:
        series = df[name]
        info: dict[str, Any] = {
            "name": str(name),
            "kind": NUMERIC if pd.api.types.is_numeric_dtype(series) else CATEGORICAL,
            "missing": int(series.isna().sum()),
            "missing_rate": float(series.isna().mean()),
            "n_unique": int(series.nunique(dropna=True)),
        }
        if info["kind"] == NUMERIC and series.notna().any():
            stats = series.describe()
            info["stats"] = {key: float(stats[key]) for key in ("mean", "std", "min", "50%", "max")}
        else:
            counts = series.value_counts(dropna=True).head(top_categories)
            info["top_values"] = {str(k): int(v) for k, v in counts.items()}
        columns.append(info)
    return {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "n_duplicates": int(df.duplicated().sum()),
        "columns": columns,
    }
