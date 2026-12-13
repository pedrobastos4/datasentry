"""Testes da validação de upload, comparação de schema e perfil."""

from __future__ import annotations

import pandas as pd
import pytest

from datasentry.data.validation import (
    UploadValidationError,
    coerce_to_schema,
    compare_schema,
    expected_schema,
    profile_dataframe,
    read_csv_upload,
)

MB = 1024 * 1024
EXPECTED = {"age": "numeric", "job": "categorical"}


def test_reads_semicolon_csv_like_the_original_dataset() -> None:
    df = read_csv_upload(b'"age";"job";"y"\n30;"admin.";"no"\n40;"services";"yes"\n', MB)

    assert list(df.columns) == ["age", "job", "y"]
    assert df["age"].tolist() == [30, 40]


def test_reads_comma_csv() -> None:
    df = read_csv_upload(b"age,job\n30,admin.\n", MB)

    assert list(df.columns) == ["age", "job"]


def test_reads_utf8_with_bom() -> None:
    df = read_csv_upload("﻿age;job\n30;técnico\n".encode(), MB)

    assert list(df.columns) == ["age", "job"]
    assert df["job"].iloc[0] == "técnico"


@pytest.mark.parametrize(
    ("content", "message", "status"),
    [
        (b"", "vazio", 422),
        (b"   \n ", "vazio", 422),
        (b"age;job\n", "nenhuma linha", 422),
        (b"age;age\n1;2\n", "repetidas", 422),
        ("age;job\n30;técnico\n".encode("latin-1"), "UTF-8", 422),
    ],
)
def test_invalid_files_give_clear_errors(content: bytes, message: str, status: int) -> None:
    with pytest.raises(UploadValidationError, match=message) as info:
        read_csv_upload(content, MB)
    assert info.value.status_code == status


def test_file_over_limit_is_rejected_with_413() -> None:
    with pytest.raises(UploadValidationError, match="grande demais") as info:
        read_csv_upload(b"age\n" + b"1\n" * 100, max_bytes=50)
    assert info.value.status_code == 413


def test_expected_schema_from_reference() -> None:
    reference = pd.DataFrame({"age": [30, 40], "job": ["a", "b"], "extra": [1, 2]})

    assert expected_schema(reference, ["age", "job"]) == EXPECTED


def test_schema_ok_with_extra_columns_and_target() -> None:
    df = pd.DataFrame({"age": [30], "job": ["admin."], "duration": [100], "y": ["no"]})

    result = compare_schema(EXPECTED, df)

    assert result.ok
    assert result.extra_columns == ["duration"]
    assert result.has_target


def test_schema_reports_missing_columns() -> None:
    result = compare_schema(EXPECTED, pd.DataFrame({"age": [30]}))

    assert not result.ok
    assert result.missing_columns == ["job"]
    assert "job" in result.error_messages()[0]


def test_schema_reports_text_in_numeric_column_with_examples() -> None:
    df = pd.DataFrame({"age": ["30", "trinta", None], "job": ["a", "b", "c"]})

    result = compare_schema(EXPECTED, df)

    assert "age" in result.type_mismatches
    assert "trinta" in result.type_mismatches["age"]


def test_schema_accepts_numbers_read_as_text() -> None:
    df = pd.DataFrame({"age": ["30", "41"], "job": ["a", "b"]})

    assert compare_schema(EXPECTED, df).ok
    assert coerce_to_schema(EXPECTED, df)["age"].tolist() == [30, 41]


def test_schema_rejects_numbers_in_categorical_column() -> None:
    df = pd.DataFrame({"age": [30], "job": [1]})

    assert "job" in compare_schema(EXPECTED, df).type_mismatches


def test_schema_validates_target_values() -> None:
    df = pd.DataFrame({"age": [30, 40], "job": ["a", "b"], "y": ["no", "talvez"]})

    result = compare_schema(EXPECTED, df)

    assert not result.ok
    assert "talvez" in result.target_errors[0]


def test_empty_target_column_means_no_labels() -> None:
    df = pd.DataFrame({"age": [30], "job": ["a"], "y": [None]})

    assert not compare_schema(EXPECTED, df).has_target


def test_profile_counts_missing_duplicates_and_stats() -> None:
    df = pd.DataFrame({"age": [30.0, 30.0, None], "job": ["a", "a", "b"]})

    profile = profile_dataframe(df)

    assert profile["n_rows"] == 3
    assert profile["n_duplicates"] == 1
    age, job = profile["columns"]
    assert age["missing"] == 1
    assert age["stats"]["mean"] == pytest.approx(30.0)
    assert job["top_values"] == {"a": 2, "b": 1}


def test_leading_blank_lines_do_not_break_separator_detection() -> None:
    df = read_csv_upload(b"\n\n age;job\n30;admin.\n".replace(b" age", b"age"), MB)

    assert list(df.columns) == ["age", "job"]
