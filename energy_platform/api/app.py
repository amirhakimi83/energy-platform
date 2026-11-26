"""Communication layer: the HTTP interface between the sensing nodes, the storage and
analytics layers, and the dashboard (which is served from here as static files)."""

from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import PoolTimeout

from energy_platform import __version__
from energy_platform.api import ingest, routes
from energy_platform.config import Settings, get_settings
from energy_platform.storage import db

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    pool = db.create_pool(settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool.open()
        yield
        pool.close()

    app = FastAPI(title="Energy platform", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.pool = pool
    app.include_router(ingest.router)
    app.include_router(routes.router)

    @app.exception_handler(PoolTimeout)
    @app.exception_handler(psycopg.OperationalError)
    async def database_unavailable(request: Request, exc: Exception) -> JSONResponse:
        # 503 rather than 500: the node keeps its batch and retries, the dashboard shows
        # the outage, and neither treats it as a bug.
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    app.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
    return app
