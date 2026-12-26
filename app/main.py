from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.bootstrap import create_schema, seed_data
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.services.ai import close_sync_http_client
from app.services.tool_queue import get_tool_queue_worker


class KnowledgeBodyLimit:
    """Limit actual bytes read by multipart and JSON parsers, including chunked bodies."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"].rstrip("/") not in {"/api/admin/knowledge", "/api/admin/knowledge/file"}):
            return await self.app(scope, receive, send)
        size = 0

        async def limited_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > 6 * 1024**2:
                raise HTTPException(413, "请求体过大")
            return message

        await self.app(scope, limited_receive, send)


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        create_schema()
        db = SessionLocal()
        try:
            seed_data(db)
        finally:
            db.close()
        worker = get_tool_queue_worker(get_settings())
        worker.start()
        app.state.tool_queue_worker = worker
        try:
            yield
        finally:
            worker = getattr(app.state, "tool_queue_worker", None)
            if worker is not None:
                worker.stop()
            close_sync_http_client()

    app = FastAPI(title="CareHarbor Python", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def no_cache_frontend_assets(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.add_middleware(KnowledgeBodyLimit)
    app.include_router(router)
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app


app = create_app()
