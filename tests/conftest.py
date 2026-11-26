"""Shared fixtures.

Tests that need PostgreSQL use the database in TEST_DATABASE_URL and are skipped when it
is not set. Every table in that database is emptied before each such test, so never
point it at a database whose data you want to keep.
"""

import os

import pytest

from energy_platform.config import Settings

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")
TABLES = "circuits, readings, forecast_runs, forecasts, bucket_scores, controlled_events, job_runs"


@pytest.fixture
def settings() -> Settings:
    return Settings(database_url=TEST_DATABASE_URL, ingest_api_key="test-key")


@pytest.fixture
def conn():
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    from energy_platform.storage import db

    with db.connect(TEST_DATABASE_URL) as connection:
        db.init_schema(connection)
        connection.execute(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE")
        yield connection


@pytest.fixture
def client(conn, settings):
    from fastapi.testclient import TestClient

    from energy_platform.api.app import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client
