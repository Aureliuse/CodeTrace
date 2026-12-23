from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from codetrace.api.app import create_app
from codetrace.config import Settings
from codetrace.storage.database import Database
from codetrace.storage.repository import DataRepository


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    settings = Settings(
        env="test",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        artifact_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        bootstrap_demo=False,
        neural_epochs=3,
        default_seed=42,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture
def database(test_settings: Settings) -> Iterator[Database]:
    db = Database(test_settings)
    yield db
    db.dispose()


@pytest.fixture
def repository(database: Database) -> DataRepository:
    return DataRepository(database)


@pytest.fixture
def client(test_settings: Settings, database: Database) -> Iterator[TestClient]:
    app = create_app(settings=test_settings, database=database, bootstrap=False)
    with TestClient(app) as test_client:
        yield test_client
