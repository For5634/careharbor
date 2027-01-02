from __future__ import annotations

import uuid
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from app.agents.autonomous import (
    AgentPrivateMemory,
    AgentRuntimeServices,
    ContextAgent,
    CoordinatorAgent,
    ResponseAgent,
    SafetyAgent,
    UnderstandingAgent,
)
from app.agents.coordinator import EventDrivenCoordinator
from app.agents.events import AgentEvent, AgentEventType, CollaborationBlackboard
from app.agents.registry import AgentRegistry
from app.agents.runtime import AgentRunResult, AgentRuntimeService, AgentStep
from app.core.config import Settings
from app.core.enums import IntentType, RiskLevel
from app.models.entities import ChatSession, UserAccount
from app.schemas.dtos import AiMessage
from app.services.agent_models import AgentModelRegistry, LlmTelemetryCollector
from app.services.assessment import adjudicate, emergency, unavailable
from app.services.ai import AiClient, PromptTemplates
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.memory import RedisShortTermMemoryStore


class EventDrivenAgentRuntimeService(AgentRuntimeService):
    """Actor-style multi-agent runtime.

    Agents observe open tasks and claim work independently. This runtime keeps
    the legacy AgentRunResult output contract for the rest of the app.
    """

    framework_name = "event_driven_multi_agent"
    max_steps = 8

    def __init__(self, db: Session, settings: Settings, memory: RedisShortTermMemoryStore | None = None):
        self.db = db
        self.settings = settings
        self.telemetry_collector = LlmTelemetryCollector()
        self.ai = AiClient(settings, telemetry_sink=self.telemetry_collector.record)
        self.knowledge = None
        self.memory = memory or RedisShortTermMemoryStore(settings)
        self.model_registry = AgentModelRegistry(settings, telemetry_sink=self.telemetry_collector.record)
        self.private_memory = AgentPrivateMemory(settings, store=self.memory)

    def run(self, user: UserAccount, session: ChatSession, original_input: str, model_input: str) -> AgentRunResult:
        collector = LlmTelemetryCollector()
        self.telemetry_collector = collector
        self.model_registry.telemetry_sink = collector.record
        if hasattr(self.ai, "telemetry_sink"):
            self.ai.telemetry_sink = collector.record
        services = AgentRuntimeServices(
            db=self.db,
            settings=self.settings,
            user=user,
            session=session,
            ai=self.ai,
            model_registry=self.model_registry,
            memory=self.memory,
            private_memory=self.private_memory,
            knowledge=self.knowledge,
            history=[],
        )
        services.history = ContextAgent(services)._load_history()
        coordinator_agent = CoordinatorAgent(services)
        agents = [
            UnderstandingAgent(services),
            SafetyAgent(services),
            ContextAgent(services),
            ResponseAgent(services),
        ]
        board = CollaborationBlackboard(
            turn_id=uuid.uuid4().hex,
            user_id=user.id,
            session_id=session.public_id,
            user_input=original_input,
            model_input=model_input,
        )
        board = board.append_event(
            AgentEvent(
                type=AgentEventType.TURN_STARTED,
                actor=coordinator_agent.name,
                message="user turn published to shared task board",
            )
        )
        registry = AgentRegistry(agents)
        final_board = EventDrivenCoordinator(registry, coordinator_agent, self.settings).run(board)
        return self._to_result(final_board, user, collector.snapshot())

    def _to_result(
        self,
        board: CollaborationBlackboard,
        user: UserAccount,
        llm_telemetry: list[dict[str, Any]] | None = None,
    ) -> AgentRunResult:
        intent = self._select_intent(board)
        risk = self._select_risk(board)
        context = board.latest_artifact("context")
        risk_artifact = board.latest_artifact("risk")
        accepted = board.accepted_artifact()
        memory_brief = "无相关历史记忆。"
        retrieved: list[SearchResult] = []
        knowledge_refused = False
        knowledge_confidence = None
        knowledge_refusal_reason = ""
        response_messages: list[AiMessage] = []
        if context:
            memory_brief = context.payload.get("memoryBrief") or memory_brief
            retrieved = context.payload.get("retrievedKnowledge") or []
            knowledge_refused = bool(context.payload.get("knowledgeRefused"))
            knowledge_confidence = context.payload.get("knowledgeConfidence")
            knowledge_refusal_reason = context.payload.get("knowledgeRefusalReason") or ""
        if accepted:
            response_messages = accepted.payload.get("messages") or []
        assessment = risk_artifact.payload.get("assessment") if risk_artifact else None
        assessment = assessment or unavailable(board.model_input)
        if risk == RiskLevel.HIGH and assessment.risk != risk:
            assessment = emergency("已升级")
        intent, assessment = adjudicate(intent, assessment)
        risk = assessment.risk
        return AgentRunResult(
            termination="ACCEPTED" if accepted and response_messages else "BUDGET_EXHAUSTED",
            intent=intent,
            risk_level=risk,
            assessment=assessment,
            retrieved_knowledge=retrieved,
            response_messages=response_messages,
            steps=self._events_to_steps(board),
            memory_brief=memory_brief,
            collaboration_events=list(board.events),
            collaboration_tasks=list(board.tasks.values()),
            collaboration_artifacts=list(board.artifacts),
            knowledge_refused=knowledge_refused,
            knowledge_confidence=knowledge_confidence,
            knowledge_refusal_reason=knowledge_refusal_reason,
            llm_telemetry=list(llm_telemetry or []),
        )

    def _select_intent(self, board: CollaborationBlackboard) -> IntentType:
        if any(event.type == AgentEventType.SAFETY_OVERRIDE for event in board.events):
            return IntentType.RISK
        artifact = board.latest_artifact("intent")
        if not artifact:
            return IntentType.CHAT
        try:
            return IntentType(str(artifact.payload.get("intent", IntentType.CHAT.value)).upper())
        except ValueError:
            return IntentType.CHAT

    def _select_risk(self, board: CollaborationBlackboard) -> RiskLevel:
        order = {RiskLevel.LOW: 1, RiskLevel.MEDIUM: 2, RiskLevel.HIGH: 3}
        highest = RiskLevel.LOW
        for artifact in board.artifacts_by_kind("risk"):
            try:
                risk = RiskLevel(str(artifact.payload.get("risk", RiskLevel.LOW.value)).upper())
            except ValueError:
                risk = RiskLevel.LOW
            if order[risk] > order[highest]:
                highest = risk
        if any(event.type == AgentEventType.SAFETY_OVERRIDE for event in board.events):
            return RiskLevel.HIGH
        return highest

    def _events_to_steps(self, board: CollaborationBlackboard) -> list[AgentStep]:
        steps = []
        for index, event in enumerate(board.events, start=1):
            detail = event.message or _compact_json(event.metadata)
            if event.artifact_id:
                detail = f"{detail}; artifact={event.artifact_id}" if detail else f"artifact={event.artifact_id}"
            steps.append(AgentStep(index, event.actor, event.type.value, detail))
        return steps


def _compact_json(value: Any) -> str:
    jsonable = _to_jsonable(value)
    if not jsonable:
        return ""
    return str(jsonable)[:240]


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if hasattr(value, "model_dump"):
        return _to_jsonable(value.model_dump())
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    return value
