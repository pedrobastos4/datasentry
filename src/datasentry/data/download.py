"""Download do dataset Bank Marketing (UCI, `bank-additional-full`, CC BY 4.0).

Uso, na raiz do projeto e com o venv ativo:

    python -m datasentry.data.download            # baixa para data/raw/
    python -m datasentry.data.download --force    # baixa de novo

O arquivo da UCI é um zip que contém outro zip (`bank-additional.zip`); o CSV
fica dentro deste segundo. A integridade é conferida pelo SHA-256 do CSV, não
do zip: assim, se a UCI reempacotar o zip sem mudar os dados, o hash continua
valendo; se os dados mudarem, o download falha em vez de seguir em silêncio.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
INNER_ZIP_NAME = "bank-additional.zip"
CSV_MEMBER = "bank-additional/bank-additional-full.csv"
# SHA-256 do CSV calculado a partir do download oficial em 2026-12-13.
CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
DEFAULT_OUTPUT = Path("data") / "raw" / "bank-additional-full.csv"
TIMEOUT_SECONDS = 60

logger = logging.getLogger(__name__)

Fetcher = Callable[[str], bytes]


class DatasetIntegrityError(Exception):
    """O conteúdo baixado não é o esperado (zip diferente ou hash divergente)."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_url(url: str) -> bytes:
    """Baixa `url` e devolve o conteúdo em bytes."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        content: bytes = response.read()
    return content


def extract_csv(outer_zip: bytes) -> bytes:
    """Extrai o CSV de dentro do zip duplo da UCI."""
    try:
        with zipfile.ZipFile(io.BytesIO(outer_zip)) as outer:
            inner_zip = outer.read(INNER_ZIP_NAME)
        with zipfile.ZipFile(io.BytesIO(inner_zip)) as inner:
            return inner.read(CSV_MEMBER)
    except zipfile.BadZipFile as exc:
        raise DatasetIntegrityError(f"O arquivo baixado não é um zip válido: {exc}") from exc
    except KeyError as exc:
        raise DatasetIntegrityError(
            f"Estrutura do zip inesperada; item não encontrado: {exc}"
        ) from exc


def verify_checksum(data: bytes, expected_sha256: str) -> None:
    actual = sha256_hex(data)
    if actual != expected_sha256:
        raise DatasetIntegrityError(
            f"SHA-256 divergente: esperado {expected_sha256}, obtido {actual}. "
            "O dataset na UCI pode ter mudado."
        )


def download_dataset(
    output_path: Path = DEFAULT_OUTPUT,
    *,
    url: str = DATASET_URL,
    expected_sha256: str = CSV_SHA256,
    force: bool = False,
    fetch: Fetcher | None = None,
) -> Path:
    """Baixa o CSV, confere o hash e salva em `output_path`.

    Se o arquivo já existir com o hash correto, não baixa de novo (a menos que
    `force=True`). O parâmetro `fetch` existe para os testes trocarem a rede
    por dados falsos; sem ele, usa `fetch_url`.
    """
    fetcher = fetch if fetch is not None else fetch_url
    if output_path.exists() and not force:
        if sha256_hex(output_path.read_bytes()) == expected_sha256:
            logger.info("Dataset já existe e está íntegro: %s", output_path)
            return output_path
        logger.warning("Arquivo existente com hash divergente; baixando de novo.")

    logger.info("Baixando %s", url)
    csv_bytes = extract_csv(fetcher(url))
    verify_checksum(csv_bytes, expected_sha256)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Grava num arquivo temporário e só depois renomeia: se o processo cair no
    # meio, não fica um CSV pela metade com o nome final.
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_bytes(csv_bytes)
    tmp_path.replace(output_path)
    logger.info("Dataset salvo em %s (%d bytes)", output_path, len(csv_bytes))
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Baixa o dataset Bank Marketing (UCI).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Caminho do CSV.")
    parser.add_argument("--force", action="store_true", help="Baixa mesmo se já existir.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        download_dataset(args.output, force=args.force)
    except (DatasetIntegrityError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
