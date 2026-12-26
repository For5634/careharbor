#!/usr/bin/env python3
"""CareHarbor single-container / Studio zero-dependency launcher.

Starts the FastAPI application on port 7860 (override with PORT / SERVER_PORT)
using local SQLite, an automatically generated session token secret, and
graceful Mock + BM25 fallback when no external LLM or embedding key is present.
"""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path
from typing import MutableMapping

import uvicorn

DEFAULT_PLACEHOLDER_SECRET = "development-only-secret-change-me"
logger = logging.getLogger("careharbor.studio")


def configure_studio_env(
    env: MutableMapping[str, str] | None = None,
    *,
    data_dir: Path | None = None,
) -> dict[str, str]:
    """Populate safe zero-dependency defaults for single-container Studio runs."""
    target = env if env is not None else os.environ
    resolved_data = data_dir or Path(target.get("CAREHARBOR_DATA_DIR", "data"))
    resolved_data.mkdir(parents=True, exist_ok=True)

    app_env = target.setdefault("APP_ENVIRONMENT", "development").strip().lower()
    if app_env not in {"prod", "production"}:
        target.setdefault("DEMO_QUICK_LOGIN", "true")
    else:
        target["DEMO_QUICK_LOGIN"] = "false"

    db_file = (resolved_data / "careharbor-studio.sqlite3").as_posix()
    excel_file = (resolved_data / "careharbor-risk-ledger.xlsx").as_posix()
    target.setdefault("DATABASE_URL", f"sqlite:///{db_file}")
    target.setdefault("EXCEL_PATH", excel_file)

    secret = target.get("AUTH_TOKEN_SECRET", "").strip()
    if app_env not in {"prod", "production"} and (not secret or secret == DEFAULT_PLACEHOLDER_SECRET):
        target["AUTH_TOKEN_SECRET"] = secrets.token_urlsafe(32)

    if not target.get("AI_PROVIDER", "").strip():
        if target.get("OPENAI_API_KEY", "").strip():
            target["AI_PROVIDER"] = "openai"
        else:
            target["AI_PROVIDER"] = "mock"

    target.setdefault("AGENT_FRAMEWORK", "event_driven_multi_agent")
    target.setdefault("AGENT_PARALLEL_CLAIMS_ENABLED", "true")

    if not target.get("KNOWLEDGE_VECTOR_ENABLED", "").strip():
        has_embedding_api = bool(target.get("EMBEDDING_API_KEY", "").strip())
        target["KNOWLEDGE_VECTOR_ENABLED"] = "true" if has_embedding_api else "false"
    target.setdefault("KNOWLEDGE_VECTOR_REQUIRED", "false")
    target.setdefault("KNOWLEDGE_CONFIDENCE_ENABLED", "false")

    target.setdefault("TOOL_QUEUE_ENABLED", "true")
    target.setdefault("ALERT_EMAIL_DELIVERY_MODE", "log")
    target.setdefault("REDIS_SOCKET_TIMEOUT_SECONDS", "0.5")

    host = target.get("SERVER_HOST") or target.get("HOST") or "0.0.0.0"
    port = str(target.get("PORT") or target.get("SERVER_PORT") or "7860")
    target["SERVER_HOST"] = host
    target["SERVER_PORT"] = port

    return {
        "host": host,
        "port": port,
        "app_environment": target["APP_ENVIRONMENT"],
        "ai_provider": target["AI_PROVIDER"],
        "agent_framework": target["AGENT_FRAMEWORK"],
        "knowledge_vector_enabled": target["KNOWLEDGE_VECTOR_ENABLED"],
        "demo_quick_login": target["DEMO_QUICK_LOGIN"],
        "database_url": target["DATABASE_URL"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    summary = configure_studio_env()
    from app.core.config import get_settings

    get_settings.cache_clear()
    logger.info(
        "Starting CareHarbor Studio on %s:%s (provider=%s, framework=%s, vector=%s, demo=%s)",
        summary["host"],
        summary["port"],
        summary["ai_provider"],
        summary["agent_framework"],
        summary["knowledge_vector_enabled"],
        summary["demo_quick_login"],
    )
    uvicorn.run(
        "app.main:app",
        host=summary["host"],
        port=int(summary["port"]),
        log_level="info",
    )


if __name__ == "__main__":
    main()
