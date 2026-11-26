from pathlib import Path

import psycopg
from psycopg_pool import ConnectionPool

SCHEMA_FILE = Path(__file__).with_name("schema.sql")

# Sessions run in UTC so every timestamp coming back from the server is UTC-aware.
# Writes that must happen together use an explicit conn.transaction() block.
CONNECT_OPTIONS = {"autocommit": True, "options": "-c TimeZone=UTC"}


def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url, **CONNECT_OPTIONS)


def create_pool(url: str, max_size: int = 8) -> ConnectionPool:
    # Opened lazily by the API: if the database is down at start-up the server still
    # comes up and answers 503, and the sensing node keeps buffering until it is back.
    return ConnectionPool(url, kwargs=CONNECT_OPTIONS, min_size=1, max_size=max_size, timeout=5, open=False)


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
