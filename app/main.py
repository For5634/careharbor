from contextlib import asynccontextmanager
import json
from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.bootstrap import create_schema, seed_data
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.core.observability import METRICS, request_id_var, sanitize_request_id
from app.services.ai import close_async_http_clients, close_sync_http_client
from app.services.memory import close_redis_memory_clients
from app.services.tool_queue import get_tool_queue_worker


class _PayloadTooLarge(Exception):
    pass


class RequestIdAndMetricsMiddleware:
    """Pure ASGI middleware propagating X-Request-ID and recording HTTP request metrics."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers_map = {k.lower(): v for k, v in scope.get("headers", ())}
        raw_id = headers_map.get(b"x-request-id")
        req_id = sanitize_request_id(raw_id.decode("latin-1", errors="ignore") if raw_id else None)
        token = request_id_var.set(req_id)
        started = time.perf_counter()
        status_code = 500
        method = scope.get("method", "GET")
        path = scope.get("path", "/")

        async def send_with_request_id(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                if b"x-request-id" not in existing:
                    headers.append((b"x-request-id", req_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            METRICS.observe_http(method, path, status_code, duration_ms)
            request_id_var.reset(token)


class KnowledgeBodyLimit:
    """Limit actual bytes read by JSON and multipart parsers, including chunked bodies."""

    KNOWLEDGE_PATHS = frozenset({"/api/admin/knowledge", "/api/admin/knowledge/file"})
    KNOWLEDGE_LIMIT_BYTES = 6 * 1024**2
    DEFAULT_API_LIMIT_BYTES = 256 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        path = scope["path"].rstrip("/")
        if path in self.KNOWLEDGE_PATHS:
            limit = self.KNOWLEDGE_LIMIT_BYTES
        elif path.startswith("/api/"):
            limit = self.DEFAULT_API_LIMIT_BYTES
        else:
            return await self.app(scope, receive, send)

        headers = {k.lower(): v for k, v in scope.get("headers", ())}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > limit:
                    await self._send_413(send)
                    return
            except ValueError:
                pass

        size = 0
        response_started = False

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        async def limited_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise _PayloadTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _PayloadTooLarge:
            if not response_started:
                await self._send_413(send)

    @staticmethod
    async def _send_413(send):
        body = json.dumps({"detail": "请求体过大"}, ensure_ascii=False).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})


class SecurityAndCacheHeadersMiddleware:
    """Pure ASGI middleware adding security headers and no-store caching without breaking streaming/413."""

    CSP_BASE = (
        "default-src 'self'; "
        "img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
    )
    CSP = (CSP_BASE + "frame-ancestors 'none'").encode("ascii")

    def __init__(self, app):
        self.app = app

    @classmethod
    def _frame_policy(cls) -> tuple[bytes, bool]:
        raw = (getattr(get_settings(), "allowed_frame_ancestors", "") or "").strip()
        if not raw:
            return cls.CSP, True
        tokens = [
            tok
            for tok in raw.split()
            if tok and not any(ch in tok for ch in (";", "\r", "\n", '"', "\\"))
        ]
        if not tokens:
            return cls.CSP, True
        csp = (cls.CSP_BASE + "frame-ancestors " + " ".join(tokens)).encode("ascii", errors="ignore")
        return csp, False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        skip_csp = path in {"/docs", "/redoc", "/openapi.json"}
        needs_no_store = path == "/" or path.startswith("/api/") or path.endswith((".html", ".js", ".css"))
        csp_header, deny_frames = self._frame_policy()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {k.lower() for k, _ in headers}
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                if deny_frames and b"x-frame-options" not in existing:
                    headers.append((b"x-frame-options", b"DENY"))
                if b"referrer-policy" not in existing:
                    headers.append((b"referrer-policy", b"strict-origin-when-cross-origin"))
                if b"permissions-policy" not in existing:
                    headers.append((b"permissions-policy", b"camera=(), microphone=(), geolocation=()"))
                if not skip_csp and b"content-security-policy" not in existing:
                    headers.append((b"content-security-policy", csp_header))
                if needs_no_store and b"cache-control" not in existing:
                    headers.append((b"cache-control", b"no-store"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app() -> FastAPI:
    settings = get_settings()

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
            await close_async_http_clients()
            close_sync_http_client()
            close_redis_memory_clients()

    app = FastAPI(
        title="CareHarbor Python",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
    )

    app.add_middleware(KnowledgeBodyLimit)
    app.add_middleware(SecurityAndCacheHeadersMiddleware)
    app.add_middleware(RequestIdAndMetricsMiddleware)
    app.include_router(router)
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    return app


app = create_app()
