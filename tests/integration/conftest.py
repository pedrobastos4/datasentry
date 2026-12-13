"""Fixtures dos testes de integração: PostgreSQL de testes + API + modelo treinado.

Os testes usam o banco `DATASENTRY_TEST_DATABASE_URL` (nunca o principal) e
são pulados se ele não estiver no ar. Para rodar:

    docker compose up -d db
    python -m pytest -m integration
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from datasentry.api.limits import MULTIPART_OVERHEAD_BYTES
from datasentry.api.main import create_app
from datasentry.config import Settings, get_settings
from datasentry.db.models import Base
from datasentry.db.session import get_session
from datasentry.models.persistence import save_model, save_reference_sample
from datasentry.models.train import train
from tests.conftest import make_bank_like

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_VERSION = "20260101T000000Z"


class _TestDatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DATASENTRY_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )
    test_database_url: str | None = None


@pytest.fixture(scope="session")
def database_url() -> str:
    url = _TestDatabaseSettings().test_database_url
    if not url:
        pytest.skip("DATASENTRY_TEST_DATABASE_URL não definida (veja .env.example).")
    if not url.rstrip("/").endswith("_test"):
        # Proteção: os testes apagam tabelas; só rodam num banco cujo nome termina em _test.
        pytest.fail(f"O banco de testes precisa terminar em '_test': {url.rsplit('/', 1)[-1]}")
    return url


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    engine = create_engine(database_url)
    try:
        engine.connect().close()
    except OperationalError:
        pytest.skip("PostgreSQL de testes fora do ar (rode: docker compose up -d db).")
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.attributes["database_url"] = database_url
    # Sobe, desce e sobe de novo: confere que a migration é reversível.
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(engine: Engine) -> Iterator[sessionmaker[Session]]:
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    yield sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture(scope="session")
def bank_data() -> pd.DataFrame:
    return make_bank_like(n_per_month=80, seed=0)


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory, bank_data: pd.DataFrame) -> Path:
    """Treina um modelo pequeno (dados sintéticos) e salva como a pasta de produção."""
    root = tmp_path_factory.mktemp("artifacts")
    result = train(bank_data, seed=0, reference_end="2008-12")
    assert result.reference_sample is not None
    directory = save_model(
        result.model, {"version": MODEL_VERSION, **result.metadata}, root / MODEL_VERSION
    )
    save_reference_sample(result.reference_sample, directory)
    # Pasta de um modelo antigo, sem amostra de referência: o sync deve ignorar.
    save_model(result.model, {"version": "old"}, root / "20250101T000000Z")
    return root


@pytest.fixture
def settings(database_url: str, artifacts_dir: Path) -> Settings:
    return Settings(
        database_url=database_url,
        artifacts_dir=artifacts_dir,
        alerts_path=PROJECT_ROOT / "configs" / "alerts.yaml",
        max_upload_mb=1,
    )


@pytest.fixture
def client(session_factory: sessionmaker[Session], settings: Settings) -> Iterator[TestClient]:
    app = create_app(body_limit=lambda: settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES)

    def override_session() -> Iterator[Session]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def model_id(client: TestClient) -> int:
    response = client.post("/models/sync")
    assert response.status_code == 200
    return int(response.json()[0]["id"])


def to_csv_bytes(df: pd.DataFrame, sep: str = ";") -> bytes:
    return df.to_csv(sep=sep, index=False).encode("utf-8")


@pytest.fixture
def production_batch(bank_data: pd.DataFrame) -> pd.DataFrame:
    # Os 3 últimos meses sintéticos (2009), depois do fim da referência.
    return bank_data.iloc[-240:].reset_index(drop=True).copy()
