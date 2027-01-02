from __future__ import annotations

import asyncio
import json
import logging
import re
import time

from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.agents.harness import DuplicateTurn, CareHarborAgentHarness
from app.core.config import Settings
from app.core.enums import RiskLevel
from app.core.observability import METRICS, get_request_id
from app.models.entities import UserAccount
from app.schemas.dtos import ChatRequest, ChatStreamEvent
from app.services.agent_models import AgentModelRegistry
from app.services.ai import split_text, has_high_risk_signal


logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.ai = AgentModelRegistry(settings).client_for("ResponseAgent")
        self.agent_harness = CareHarborAgentHarness(db, settings)
        self.last_stream_telemetry: dict[str, float | str] | None = None

    async def stream_chat(self, user: UserAccount, request: ChatRequest):
        emitted = False
        finished = False
        harness_completed = False
        started_at = time.perf_counter()
        harness_ms = 0.0
        ttft_ms: float | None = None
        try:
            outcome = await run_in_threadpool(self.agent_harness.run, user, request)
            harness_completed = True
            harness_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            try:
                # Queue-backed plans are already committed atomically with the
                # report. The MCP fallback is also dispatched before streaming
                # so client disconnects cannot silently skip high-risk actions.
                await self.agent_harness.dispatch_tools(outcome.tool_plan)
            except Exception as exc:
                logger.error("Tool dispatch failed (%s) request_id=%s", type(exc).__name__, get_request_id())
            fixed = None
            if outcome.risk_level == RiskLevel.HIGH.value:
                fixed = high_risk_safe_response()
            elif getattr(getattr(outcome, "assessment", None), "status", "") == "unavailable":
                fixed = "我想先确认一下，你现在安全吗？如果有立即的危险，请联系身边可信任的人和当地紧急服务。"
            elif getattr(outcome, "termination", "ACCEPTED") != "ACCEPTED":
                fixed = "这次回复未能完成，请稍后重试。如有紧急危险，请立即联系当地紧急服务。"
            elif outcome.knowledge_refused:
                fixed = self.settings.knowledge_confidence_refusal_message
            if fixed:
                await run_in_threadpool(self.agent_harness.save_assistant_message, user, outcome.session, fixed)
            sid = outcome.session.public_id
            yield sse("meta", ChatStreamEvent(type="meta", sessionId=sid).model_dump())
            if fixed:
                emitted = True
                for token in split_text(fixed, 12):
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                    yield sse("token", ChatStreamEvent(type="token", sessionId=sid, content=token).model_dump())
            else:
                assistant = []
                async for token in student_tokens(self.ai.stream(outcome.response_messages)):
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                    assistant.append(token)
                    yield sse("token", ChatStreamEvent(type="token", sessionId=sid, content=token).model_dump())
                if not assistant:
                    raise RuntimeError("empty stream")
                await run_in_threadpool(
                    self.agent_harness.save_assistant_message,
                    user,
                    outcome.session,
                    "".join(assistant),
                )
            total_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            recorded_ttft = ttft_ms if ttft_ms is not None else total_ms
            stream_ai_telemetry = None if fixed else getattr(self.ai, "last_telemetry", None)
            self.last_stream_telemetry = {
                "session_id": sid,
                "harness_ms": harness_ms,
                "ttft_ms": recorded_ttft,
                "total_ms": total_ms,
            }
            trace_stream_payload: dict[str, object] = {
                "harnessMs": harness_ms,
                "ttftMs": recorded_ttft,
                "totalMs": total_ms,
                "deterministic": bool(fixed),
            }
            if isinstance(stream_ai_telemetry, dict):
                usage = stream_ai_telemetry.get("usage") or {}
                trace_stream_payload["streamCall"] = {
                    "agent": "ResponseAgent",
                    "provider": stream_ai_telemetry.get("provider", ""),
                    "model": stream_ai_telemetry.get("model", ""),
                    "mode": "stream",
                    "status": stream_ai_telemetry.get("status", "ok"),
                    "attempts": int(stream_ai_telemetry.get("attempts", 1) or 1),
                    "latencyMs": stream_ai_telemetry.get("latency_ms", 0.0),
                    "promptTokens": int(usage.get("prompt_tokens", 0) or 0),
                    "completionTokens": int(usage.get("completion_tokens", 0) or 0),
                    "totalTokens": int(usage.get("total_tokens", 0) or 0),
                    "estimated": bool(usage.get("estimated", False)),
                }
            if outcome.trace_id is not None and hasattr(self.agent_harness, "record_stream_telemetry"):
                await run_in_threadpool(
                    self.agent_harness.record_stream_telemetry,
                    outcome.trace_id,
                    trace_stream_payload,
                )
            METRICS.inc_chat_stream("high_risk" if outcome.risk_level == RiskLevel.HIGH.value else "completed")
            logger.info(
                "Chat stream telemetry request_id=%s session=%s harness_ms=%.2f ttft_ms=%.2f total_ms=%.2f",
                get_request_id(),
                sid,
                harness_ms,
                recorded_ttft,
                total_ms,
            )
            finished = True
            yield sse("done", ChatStreamEvent(type="done", sessionId=outcome.session.public_id).model_dump())
        except Exception as exc:
            METRICS.inc_chat_stream("duplicate" if isinstance(exc, DuplicateTurn) else "error")
            logger.error("Chat stream failed (%s) request_id=%s", type(exc).__name__, get_request_id())
            if not emitted and (getattr(self.agent_harness, "emergency_required", False)
                                or has_high_risk_signal(getattr(request, "message", ""))):
                yield sse("token", ChatStreamEvent(type="token", sessionId=request.sessionId,
                                                   content=high_risk_safe_response()).model_dump())
            yield sse(
                "error",
                ChatStreamEvent(
                    type="error",
                    sessionId=request.sessionId,
                    message="该请求已处理，请勿重复提交。" if isinstance(exc, DuplicateTurn) else "本轮服务异常，记录可能未保存，请稍后重试。",
                ).model_dump(),
            )
        finally:
            if not finished and harness_completed and hasattr(self.agent_harness, "interrupt"):
                try:
                    await asyncio.shield(run_in_threadpool(self.agent_harness.interrupt))
                except BaseException:
                    logger.error("Failed to persist stream interruption request_id=%s", get_request_id())


async def managed_chat_stream(bind, user_id: int, request: ChatRequest, settings: Settings):
    """Own a dedicated SQLAlchemy Session for the full StreamingResponse lifetime.

    FastAPI closes request-scoped Depends(get_db) sessions before StreamingResponse
    starts iterating. Opening and closing a dedicated session here prevents pool
    leaks, detached ORM instances, and event-loop blocking during setup.
    """
    factory = sessionmaker(bind=bind, autoflush=False, autocommit=False)
    stream_db = factory()
    try:
        def _init_turn():
            stream_user = stream_db.get(UserAccount, user_id)
            if stream_user is None:
                raise ValueError("User not found")
            return stream_user, ChatService(stream_db, settings)

        stream_user, service = await run_in_threadpool(_init_turn)
        async for chunk in service.stream_chat(stream_user, request):
            yield chunk
    except Exception as exc:
        METRICS.inc_chat_stream("error")
        logger.error("Managed chat stream setup failed (%s) request_id=%s", type(exc).__name__, get_request_id())
        if has_high_risk_signal(getattr(request, "message", "")):
            yield sse(
                "token",
                ChatStreamEvent(
                    type="token",
                    sessionId=request.sessionId,
                    content=high_risk_safe_response(),
                ).model_dump(),
            )
        yield sse(
            "error",
            ChatStreamEvent(
                type="error",
                sessionId=request.sessionId,
                message="本轮服务异常，记录可能未保存，请稍后重试。",
            ).model_dump(),
        )
    finally:
        try:
            await asyncio.shield(run_in_threadpool(stream_db.close))
        except BaseException:
            stream_db.close()


async def student_tokens(stream):
    """Keep a bounded lookbehind so split internal labels never reach the browser."""
    blocked = re.compile(
        r"riskLevel|emotionScore|emotion_score|privateMemoryKey|private_memory|SAFETY_OVERRIDE|assessment_json|tool_plan|风险等级|评估分数|(?:risk|intent)\s{0,8}[:=]|系统提示词",
        re.I,
    )
    pending = ""
    emitted_any = False
    async for token in stream:
        pending += token
        if blocked.search(pending):
            fallback = "我可以继续和你讨论目前遇到的问题。"
            yield f"\n\n{fallback}" if emitted_any else fallback
            return
        if len(pending) > 64:
            chunk = pending[:-32]
            emitted_any = True
            yield chunk
            pending = pending[-32:]
    if pending:
        yield pending


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def high_risk_safe_response() -> str:
    return (
        "我很担心你和身边人的安全。如果有人正面临危险、已经受伤或可能服药过量，"
        "请立即联系当地紧急服务，不要等我回复。"
        "可以对接线员说：“事发地点是……，现在发生了……，请马上派人来帮忙。”"
        "不需要在这里发地址。请停止可能造成伤害的行动，在确保自身安全的前提下远离危险物品和冲突现场，"
        "马上联系能到场的可信任的人陪伴或协助求助，不要独自冒险。"
        "你现在安全吗？有人能陪你吗？"
    )
