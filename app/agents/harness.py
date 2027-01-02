from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.agents.factory import create_agent_runtime
from app.agents.runtime import AgentStep
from app.core.config import Settings
from app.core.enums import IntentType, MessageRole
from app.models.entities import ChatTurn, ChatMessage, ChatSession, PsychologicalReport, UserAccount
from app.schemas.dtos import AiMessage, ChatRequest
from app.services.assessment import PsychologyAssessment, adjudicate, emergency
from app.services.ai import has_high_risk_signal
from app.services.knowledge import SearchResult
from app.services.mcp_client import CareHarborMcpToolClient
from app.services.memory import RedisShortTermMemoryStore
from app.services.privacy import PrivacySanitizer
from app.services.tool_queue import ToolQueueService
from app.services.trace import AgentTraceService


@dataclass
class AgentToolPlan:
    report_id: int | None
    risk_level: str | None
    enqueued: bool = False

    @property
    def requires_tools(self) -> bool:
        return self.report_id is not None


@dataclass
class AgentHarnessOutcome:
    session: ChatSession
    original_input: str
    model_input: str
    intent: IntentType
    risk_level: str | None
    assessment: PsychologyAssessment | None
    response_messages: list[AiMessage]
    agent_steps: list[AgentStep]
    retrieved_knowledge: list[SearchResult]
    knowledge_refused: bool
    knowledge_confidence: float | None
    knowledge_refusal_reason: str
    report_id: int | None
    tool_plan: AgentToolPlan
    trace_id: int | None
    termination: str = "ACCEPTED"


class DuplicateTurn(Exception):
    pass


class CareHarborAgentHarness:
    """Runtime harness for one CareHarbor agent turn.

    The harness owns business orchestration around the agent runtime. HTTP/SSE
    code can stay thin while this class manages input preparation, persistence,
    risk report creation, tool planning, and trace data.
    """

    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.privacy = PrivacySanitizer()
        self.memory = RedisShortTermMemoryStore(settings)

    def run(self, user: UserAccount, request: ChatRequest) -> AgentHarnessOutcome:
        self.turn = None
        self.emergency_required = has_high_risk_signal(request.message)
        original_input = request.message.strip()
        model_input = self.privacy.sanitize(original_input)
        request_key = f"{user.id}:{request.requestId}" if request.requestId else f"{user.id}:{uuid.uuid4().hex}"
        if request.requestId and self.db.get(ChatTurn, request_key):
            raise DuplicateTurn()
        session = self._resolve_session(user, request.sessionId, original_input)
        try:
            agent_run = create_agent_runtime(self.db, self.settings, memory=self.memory).run(
                user, session, original_input, model_input
            )
        except Exception:
            self.db.rollback()
            raise
        if self.emergency_required or agent_run.risk_level.value == "HIGH":
            if agent_run.assessment is None or agent_run.assessment.risk.value != "HIGH":
                agent_run.assessment = emergency("安全底线升级")
        if agent_run.assessment is not None:
            agent_run.intent, agent_run.assessment = adjudicate(agent_run.intent, agent_run.assessment)
            agent_run.risk_level = agent_run.assessment.risk
        self.emergency_required = agent_run.risk_level.value == "HIGH"
        turn = ChatTurn(request_key=request_key, session_id=session.id, status="STREAMING")
        self.db.add(turn)
        self.db.add(ChatMessage(user_id=user.id, session_id=session.id,
                                role=MessageRole.USER.value, content=original_input))
        session.touch()

        report = None
        risk_level = None
        enqueued = False
        try:
            self.db.flush()
            report = self._create_report(user, session, original_input, agent_run)
            risk_level = report.risk_level if report is not None else None
            if report is not None and self.settings.tool_queue_enabled:
                ToolQueueService(self.db, self.settings).enqueue_report(report.id, risk_level, commit=False)
                enqueued = True
            turn.report_id = report.id if report else None
            self.db.commit()
            self.turn = turn
            self.memory.append(session.public_id, MessageRole.USER.value, original_input)
        except IntegrityError as exc:
            self.db.rollback()
            if request.requestId and self.db.get(ChatTurn, request_key) is not None:
                raise DuplicateTurn() from exc
            raise
        except Exception:
            self.db.rollback()
            raise

        trace = None
        try:
            trace = AgentTraceService(self.db).save_run(
                user=user, session=session, original_input=original_input,
                sanitized_input=model_input, memory_brief=agent_run.memory_brief,
                agent_run=agent_run, report_id=report.id if report else None,
            )
        except Exception:
            self.db.rollback()
            logging.getLogger(__name__).error("Agent trace write failed")
        tool_plan = AgentToolPlan(
            report_id=report.id if report is not None else None,
            risk_level=risk_level,
            enqueued=enqueued,
        )
        return AgentHarnessOutcome(
            session=session,
            original_input=original_input,
            model_input=model_input,
            intent=agent_run.intent,
            risk_level=risk_level,
            assessment=agent_run.assessment,
            response_messages=agent_run.response_messages,
            agent_steps=agent_run.steps,
            retrieved_knowledge=agent_run.retrieved_knowledge,
            knowledge_refused=agent_run.knowledge_refused,
            knowledge_confidence=agent_run.knowledge_confidence,
            knowledge_refusal_reason=agent_run.knowledge_refusal_reason,
            report_id=report.id if report is not None else None,
            tool_plan=tool_plan,
            termination=agent_run.termination,
            trace_id=trace.id if trace else None,
        )

    def save_assistant_message(self, user: UserAccount, session: ChatSession, content: str) -> None:
        if self.turn:
            self.turn.status = "COMPLETED"
        self.save_message(user, session, MessageRole.ASSISTANT, content)

    def interrupt(self) -> None:
        self.db.rollback()
        if self.turn and self.turn.status == "STREAMING":
            self.turn.status = "INTERRUPTED"
            self.db.commit()

    async def dispatch_tools(self, tool_plan: AgentToolPlan) -> list[str]:
        if tool_plan.report_id is None:
            return []
        if tool_plan.enqueued:
            return ["queued"]
        if self.settings.tool_queue_enabled:
            await run_in_threadpool(
                ToolQueueService(self.db, self.settings).enqueue_report,
                tool_plan.report_id,
                tool_plan.risk_level,
            )
            return ["queued"]
        return await asyncio.wait_for(CareHarborMcpToolClient(self.settings).handle_report(
            tool_plan.report_id, tool_plan.risk_level), timeout=15)

    def record_stream_telemetry(self, trace_id: int | None, telemetry: dict) -> None:
        if not trace_id or not telemetry:
            return
        try:
            AgentTraceService(self.db).append_stream_telemetry(trace_id, telemetry)
        except Exception:
            self.db.rollback()
            logging.getLogger(__name__).warning("Stream telemetry persistence failed for trace_id=%s", trace_id)

    def save_message(self, user: UserAccount, session: ChatSession, role: MessageRole, content: str) -> None:
        self.db.add(ChatMessage(user_id=user.id, session_id=session.id, role=role.value, content=content))
        session.touch()
        self.db.add(session)
        self.db.commit()
        self.memory.append(session.public_id, role.value, content)

    def _resolve_session(self, user: UserAccount, public_id: str | None, text: str) -> ChatSession:
        if public_id:
            session = self.db.query(ChatSession).filter(ChatSession.public_id == public_id, ChatSession.user_id == user.id).first()
            if session is None:
                raise ValueError("Session not found")
            return session
        session = ChatSession(public_id=uuid.uuid4().hex, user_id=user.id, title=text[:36])
        self.db.add(session)
        self.db.flush()
        return session

    def _create_report(self, user: UserAccount, session: ChatSession, text: str, agent_run) -> PsychologicalReport | None:
        if not agent_run.requires_report or agent_run.assessment is None:
            return None
        report = PsychologicalReport(
            user_id=user.id,
            session_id=session.id,
            content=text,
            intent=agent_run.intent.value,
            emotion=agent_run.assessment.emotion.value,
            emotion_score=agent_run.assessment.emotion_score,
            risk_level=agent_run.assessment.risk.value,
            confidence=agent_run.assessment.confidence,
            summary=agent_run.assessment.summary,
        )
        self.db.add(report)
        self.db.flush()
        return report
