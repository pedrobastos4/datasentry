"""Testes de fumaça: confirmam que o pacote está instalado corretamente."""

from importlib.metadata import version
from pathlib import Path

import datasentry


def test_version_matches_installed_metadata() -> None:
    assert datasentry.__version__ == version("datasentry")


def test_package_is_imported_from_src_folder() -> None:
    # Com o src layout e `pip install -e .`, o import precisa vir de src/datasentry.
    # Se este teste falhar, o pacote não foi instalado em modo editável.
    package_dir = Path(datasentry.__file__).resolve().parent
    assert package_dir.parent.name == "src"
