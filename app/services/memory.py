
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from importlib import import_module
from typing import Any, Protocol

from app.core.config import Settings
from app.core.time import utcnow
from app.models.entities import ChatMessage
from app.schemas.dtos import AiMessage
from app.services.privacy import PrivacySanitizer


logger = logging.getLogger(__name__)

_REDIS_POOL_LOCK = threading.Lock()
_REDIS_CLIENTS: dict[tuple[str, float], Any] = {}
_REDIS_FAILED_UNTIL: dict[tuple[str, float], float] = {}
_REDIS_CONNECT_COOLDOWN_SECONDS = 30.0
_REDIS_RUNTIME_COOLDOWN_SECONDS = 10.0


def close_redis_memory_clients() -> None:
    """Close all pooled Redis short-term memory clients on shutdown or test cleanup."""
    with _REDIS_POOL_LOCK:
        clients = list(_REDIS_CLIENTS.values())
        _REDIS_CLIENTS.clear()
        _REDIS_FAILED_UNTIL.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass
        pool = getattr(client, "connection_pool", None)
        if pool is not None:
            try:
                pool.disconnect()
            except Exception:
                pass


class MemoryCompactionSettings(Protocol):
    memory_compaction_enabled: bool
    memory_compaction_recent_messages: int
    memory_summary_max_chars: int


class RedisShortTermMemoryStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.privacy = PrivacySanitizer()
        self._pool_key = (
            str(getattr(settings, "redis_url", "")),
            float(getattr(settings, "redis_socket_timeout_seconds", 2.0)),
        )
        self.client = self._connect()

    def _handle_runtime_error(self, operation: str, exc: Exception) -> None:
        logger.warning("Redis memory %s unavailable: %s", operation, exc)
        pool_key = getattr(self, "_pool_key", None)
        if pool_key is None:
            return
        with _REDIS_POOL_LOCK:
            cached = _REDIS_CLIENTS.get(pool_key)
            if cached is self.client:
                _REDIS_CLIENTS.pop(pool_key, None)
            _REDIS_FAILED_UNTIL[pool_key] = time.monotonic() + _REDIS_RUNTIME_COOLDOWN_SECONDS
        self.client = None

    def load_recent(self, session_public_id: str) -> list[AiMessage]:
        client = self.client
        if client is None:
            return []
        try:
            return self._read(session_public_id, self.settings.redis_memory_max_messages, client=client)
        except Exception as exc:
            self._handle_runtime_error("read", exc)
            return []

    def messages_from_rows(self, rows: list[ChatMessage]) -> list[AiMessage]:
        return [self._message_from_row(row) for row in rows]

    def append(self, session_public_id: str, role: str, content: str) -> None:
        client = self.client
        if client is None:
            return
        key = self._key(session_public_id)
        payload = self._serialize(role, content)
        try:
            pipe = client.pipeline()
            pipe.rpush(key, payload)
            pipe.ltrim(key, -self.settings.redis_memory_max_messages, -1)
            pipe.expire(key, self.settings.redis_memory_ttl_seconds)
            pipe.execute()
        except Exception as exc:
            self._handle_runtime_error("append", exc)

    def replace(self, session_public_id: str, messages: list[AiMessage]) -> None:
        client = self.client
        if client is None:
            return
        key = self._key(session_public_id)
        try:
            pipe = client.pipeline()
            pipe.delete(key)
            if messages:
                pipe.rpush(key, *[self._serialize(message.role, message.content) for message in messages])
                pipe.ltrim(key, -self.settings.redis_memory_max_messages, -1)
                pipe.expire(key, self.settings.redis_memory_ttl_seconds)
            pipe.execute()
        except Exception as exc:
            self._handle_runtime_error("replace", exc)

    def _read(self, session_public_id: str, limit: int, *, client=None) -> list[AiMessage]:
        active = client if client is not None else self.client
        if active is None:
            return []
        raw_items = active.lrange(self._key(session_public_id), -limit, -1)
        messages = []
        for raw in raw_items:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            role = str(data.get("role", "")).lower()
            content = str(data.get("content", ""))
            if role and content:
                messages.append(AiMessage(role=role, content=self.privacy.sanitize(content)))
        return messages

    def _connect(self):
        pool_key = getattr(
            self,
            "_pool_key",
            (
                str(getattr(self.settings, "redis_url", "")),
                float(getattr(self.settings, "redis_socket_timeout_seconds", 2.0)),
            ),
        )
        now = time.monotonic()
        with _REDIS_POOL_LOCK:
            cached = _REDIS_CLIENTS.get(pool_key)
            if cached is not None:
                return cached
            failed_until = _REDIS_FAILED_UNTIL.get(pool_key, 0.0)
            if now < failed_until:
                return None

        try:
            redis_module = import_module("redis")
        except ModuleNotFoundError as exc:
            raise RuntimeError("请先安装 requirements.txt 中的 redis 依赖") from exc

        client = None
        try:
            client = redis_module.Redis.from_url(
                self.settings.redis_url,
                decode_responses=True,
                socket_timeout=self.settings.redis_socket_timeout_seconds,
                socket_connect_timeout=self.settings.redis_socket_timeout_seconds,
                max_connections=32,
            )
            client.ping()
        except Exception as exc:
            if client is not None:
                try:
                    client.close()
                    pool = getattr(client, "connection_pool", None)
                    if pool is not None:
                        pool.disconnect()
                except Exception:
                    pass
            with _REDIS_POOL_LOCK:
                _REDIS_FAILED_UNTIL[pool_key] = time.monotonic() + _REDIS_CONNECT_COOLDOWN_SECONDS
            logger.warning("Redis memory disabled: %s", exc)
            return None

        with _REDIS_POOL_LOCK:
            existing = _REDIS_CLIENTS.get(pool_key)
            if existing is not None:
                try:
                    client.close()
                    pool = getattr(client, "connection_pool", None)
                    if pool is not None:
                        pool.disconnect()
                except Exception:
                    pass
                return existing
            _REDIS_CLIENTS[pool_key] = client
            _REDIS_FAILED_UNTIL.pop(pool_key, None)
            return client

    def _message_from_row(self, row: ChatMessage) -> AiMessage:
        return AiMessage(role=row.role.lower(), content=self.privacy.sanitize(row.content))

    def _serialize(self, role: str, content: str) -> str:
        return json.dumps(
            {
                "role": role.lower(),
                "content": self.privacy.sanitize(content),
                "createdAt": utcnow().isoformat(),
            },
            ensure_ascii=False,
        )

    def _key(self, session_public_id: str) -> str:
        return f"careharbor:short-term-memory:{session_public_id}"


def verified_history(db, session, memory, settings):
    # A nonempty cache may have missed a write. Compare the bounded window,
    # including order, against the durable transcript before risk assessment.
    rows = (db.query(ChatMessage).filter(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.id.desc()).limit(settings.redis_memory_max_messages).all())
    history = memory.messages_from_rows(list(reversed(rows)))
    if memory.load_recent(session.public_id) != history:
        memory.replace(session.public_id, history)
    return history


def compact_history_for_prompt(
    history: list[AiMessage],
    settings: MemoryCompactionSettings,
    current_input: str = "",
) -> tuple[list[AiMessage], str]:
    """Return bounded prompt history plus a student-safe memory brief.

    The summary is deterministic and avoids diagnostic labels. It is intended
    for prompt context and auditability, not for student-facing display.
    """

    sanitized = [AiMessage(role=item.role, content=PrivacySanitizer().sanitize(item.content)) for item in history]
    if not sanitized:
        return [], "无相关历史记忆。"

    recent_count = max(2, int(getattr(settings, "memory_compaction_recent_messages", 8)))
    max_chars = max(120, int(getattr(settings, "memory_summary_max_chars", 500)))
    brief = summarize_history_for_memory(sanitized, current_input, max_chars)

    if not getattr(settings, "memory_compaction_enabled", True) or len(sanitized) <= recent_count:
        return sanitized, brief

    recent = sanitized[-recent_count:]
    summary_message = AiMessage(
        role="system",
        content=(
            "历史摘要（仅供 CareHarbor 内部上下文使用；不要向学生展示；"
            "不要据此输出诊断、风险等级或后台标签）：\n" + brief
        ),
    )
    return [summary_message, *recent], brief


def summarize_history_for_memory(history: list[AiMessage], current_input: str = "", max_chars: int = 500) -> str:
    privacy = PrivacySanitizer()
    user_points = []
    assistant_points = []
    for message in history:
        content = " ".join(privacy.sanitize(message.content).split())
        if not content:
            continue
        if message.role == "user":
            user_points.append(content)
        elif message.role == "assistant":
            assistant_points.append(content)

    parts = []
    if user_points:
        parts.append("学生近期关注：" + "；".join(_clip(item, 80) for item in user_points[-4:]))
    if assistant_points:
        parts.append("已给过的支持：" + "；".join(_clip(item, 70) for item in assistant_points[-3:]))
    if current_input:
        parts.append("本轮输入关注：" + _clip(privacy.sanitize(current_input), 80))
    if not parts:
        return "无相关历史记忆。"
    return _clip("\n".join(parts), max_chars)


def _clip(text: str, limit: int) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(0, limit - 3)] + "..."
