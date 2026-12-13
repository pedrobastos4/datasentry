"""Testes do download do dataset. Nenhum teste acessa a internet: a rede é
substituída por uma função que devolve um zip falso montado em memória."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from datasentry.data.download import (
    CSV_MEMBER,
    INNER_ZIP_NAME,
    DatasetIntegrityError,
    download_dataset,
    extract_csv,
    main,
    sha256_hex,
)

FAKE_CSV = b'"age";"y"\n56;"no"\n'


def make_uci_zip(csv_bytes: bytes = FAKE_CSV, member: str = CSV_MEMBER) -> bytes:
    """Monta um zip com a mesma estrutura do da UCI (zip dentro de zip)."""
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w") as inner:
        inner.writestr(member, csv_bytes)
    outer_buffer = io.BytesIO()
    with zipfile.ZipFile(outer_buffer, "w") as outer:
        outer.writestr(INNER_ZIP_NAME, inner_buffer.getvalue())
    return outer_buffer.getvalue()


class FakeFetcher:
    """Substitui a rede e conta quantas vezes foi chamado."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.payload


def test_extract_csv_reads_nested_zip() -> None:
    assert extract_csv(make_uci_zip()) == FAKE_CSV


def test_extract_csv_rejects_unexpected_structure() -> None:
    with pytest.raises(DatasetIntegrityError, match="item não encontrado"):
        extract_csv(make_uci_zip(member="outro/arquivo.csv"))


def test_extract_csv_rejects_non_zip() -> None:
    with pytest.raises(DatasetIntegrityError, match="zip válido"):
        extract_csv(b"<html>erro 500</html>")


def test_download_writes_file_with_valid_hash(tmp_path: Path) -> None:
    output = tmp_path / "raw" / "data.csv"
    fetcher = FakeFetcher(make_uci_zip())

    result = download_dataset(output, expected_sha256=sha256_hex(FAKE_CSV), fetch=fetcher)

    assert result == output
    assert output.read_bytes() == FAKE_CSV
    assert not output.with_suffix(".csv.tmp").exists()


def test_download_fails_on_hash_mismatch_and_writes_nothing(tmp_path: Path) -> None:
    output = tmp_path / "data.csv"
    fetcher = FakeFetcher(make_uci_zip())

    with pytest.raises(DatasetIntegrityError, match="SHA-256 divergente"):
        download_dataset(output, expected_sha256="0" * 64, fetch=fetcher)

    assert not output.exists()


def test_download_skips_when_file_is_already_valid(tmp_path: Path) -> None:
    output = tmp_path / "data.csv"
    output.write_bytes(FAKE_CSV)
    fetcher = FakeFetcher(make_uci_zip())

    download_dataset(output, expected_sha256=sha256_hex(FAKE_CSV), fetch=fetcher)

    assert fetcher.calls == 0


def test_download_replaces_corrupted_file(tmp_path: Path) -> None:
    output = tmp_path / "data.csv"
    output.write_bytes(b"corrompido")
    fetcher = FakeFetcher(make_uci_zip())

    download_dataset(output, expected_sha256=sha256_hex(FAKE_CSV), fetch=fetcher)

    assert fetcher.calls == 1
    assert output.read_bytes() == FAKE_CSV


def test_force_downloads_again(tmp_path: Path) -> None:
    output = tmp_path / "data.csv"
    output.write_bytes(FAKE_CSV)
    fetcher = FakeFetcher(make_uci_zip())

    download_dataset(output, expected_sha256=sha256_hex(FAKE_CSV), force=True, fetch=fetcher)

    assert fetcher.calls == 1


def test_main_returns_error_code_on_integrity_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Troca a função de rede do módulo por uma que devolve algo que não é zip.
    monkeypatch.setattr("datasentry.data.download.fetch_url", FakeFetcher(b"nao e zip"))

    assert main(["--output", str(tmp_path / "data.csv")]) == 1
