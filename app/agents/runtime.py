from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.enums import IntentType, MessageRole, RiskLevel
from app.models.entities import ChatMessage, ChatSession, UserAccount
from app.schemas.dtos import AiMessage
from app.services.agent_models import AgentModelRegistry, LlmTelemetryCollector
from app.services.ai import (
    AiClient,
    PromptTemplates,
    complete_with_options,
    has_consult_signal,
    has_high_risk_signal,
    parse_intent_label,
)
from app.services.assessment import PsychologicalAssessmentService, PsychologyAssessment, adjudicate, unavailable
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.memory import RedisShortTermMemoryStore, compact_history_for_prompt, verified_history
from app.services.skills import CareHarborSkillLibrary

logger = logging.getLogger(__name__)


GENERAL_TASK_WORDS = [
    "java", "python", "javascript", "代码", "编程", "程序", "算法", "数据库", "spring", "maven",
    "前端", "后端", "项目", "接口", "bug", "报错", "作业", "论文", "翻译", "总结", "解释",
    "怎么写", "推荐", "查询", "天气", "路线",
]


@dataclass
class AgentStep:
    step: int
    agent: str
    action: str
    observation: str


@dataclass
class AgentContext:
    user: UserAccount
    session: ChatSession
    original_input: str
    model_input: str
    memory_loaded: bool = False
    intent_routed: bool = False
    knowledge_handled: bool = False
    risk_assessed: bool = False
    response_planned: bool = False
    finished: bool = False
    memory_brief: str = "无相关历史记忆。"
    intent: IntentType | None = None
    risk_level: RiskLevel = RiskLevel.LOW
    assessment: PsychologyAssessment | None = None
    knowledge_query: str = ""
    retrieved_knowledge: list[SearchResult] = field(default_factory=list)
    knowledge_refused: bool = False
    knowledge_confidence: float | None = None
    knowledge_refusal_reason: str = ""
    safety_history: list[AiMessage] = field(default_factory=list)
    model_history: list[AiMessage] = field(default_factory=list)
    response_messages: list[AiMessage] = field(default_factory=list)
    response_agent: str = ""
    response_plan: str = ""
    steps: list[AgentStep] = field(default_factory=list)


@dataclass
class AgentRunResult:
    intent: IntentType
    risk_level: RiskLevel
    assessment: PsychologyAssessment | None
    retrieved_knowledge: list[SearchResult]
    response_messages: list[AiMessage]
    steps: list[AgentStep]
    memory_brief: str
    termination: str = "ACCEPTED"
    collaboration_events: list[Any] = field(default_factory=list)
    collaboration_tasks: list[Any] = field(default_factory=list)
    collaboration_artifacts: list[Any] = field(default_factory=list)
    knowledge_refused: bool = False
    knowledge_confidence: float | None = None
    knowledge_refusal_reason: str = ""
    llm_telemetry: list[dict[str, Any]] = field(default_factory=list)

    @property
    def requires_report(self) -> bool:
        return self.intent != IntentType.CHAT


class AgentRuntimeService:
    max_steps = 8

    def __init__(self, db: Session, settings: Settings, memory: RedisShortTermMemoryStore | None = None):
        self.db = db
        self.settings = settings
        self.telemetry_collector = LlmTelemetryCollector()
        self.model_registry = AgentModelRegistry(settings, telemetry_sink=self.telemetry_collector.record)
        self.ai = self.model_registry.client_for("ResponseAgent")
        self.knowledge = None
        self.memory = memory or RedisShortTermMemoryStore(settings)
        self.assessment = PsychologicalAssessmentService(self.model_registry.client_for("RiskGuardianAgent"))

    def run(self, user: UserAccount, session: ChatSession, original_input: str, model_input: str) -> AgentRunResult:
        self.telemetry_collector = LlmTelemetryCollector()
        self.model_registry.telemetry_sink = self.telemetry_collector.record
        if hasattr(self.assessment, "ai") and hasattr(self.assessment.ai, "telemetry_sink"):
            self.assessment.ai.telemetry_sink = self.telemetry_collector.record
        context = AgentContext(user=user, session=session, original_input=original_input, model_input=model_input)
        agents = [
            self.memory_agent,
            self.supervisor_agent,
            self.risk_guardian_agent,
            self.knowledge_agent,
            self.companion_agent,
            self.counselor_agent,
        ]
        for step in range(1, self.max_steps + 1):
            if context.finished:
                break
            for agent in agents:
                if agent(step, context):
                    break
        return self._result(context)

    def _result(self, context: AgentContext) -> AgentRunResult:
        completed = context.response_planned and context.assessment is not None
        if not completed:
            context.assessment = context.assessment or unavailable(context.model_input)
            context.intent, context.assessment = adjudicate(context.intent or IntentType.CHAT, context.assessment)
            context.risk_level = context.assessment.risk
            context.steps.append(AgentStep(len(context.steps)+1, "Controller", "BUDGET_EXHAUSTED", "no approved response"))
        return AgentRunResult(
            termination="ACCEPTED" if completed else "BUDGET_EXHAUSTED",
            intent=context.intent or IntentType.CHAT,
            risk_level=context.risk_level,
            assessment=context.assessment,
            retrieved_knowledge=context.retrieved_knowledge,
            response_messages=context.response_messages,
            steps=context.steps,
            memory_brief=context.memory_brief,
            knowledge_refused=context.knowledge_refused,
            knowledge_confidence=context.knowledge_confidence,
            knowledge_refusal_reason=context.knowledge_refusal_reason,
            llm_telemetry=self.telemetry_collector.snapshot(),
        )

    def memory_agent(self, step: int, context: AgentContext) -> bool:
        if context.memory_loaded:
            return False
        history = verified_history(self.db, context.session, self.memory, self.settings)
        context.safety_history = history
        source = "verified_history"
        compacted_history, deterministic_brief = compact_history_for_prompt(history, self.settings, context.model_input)
        context.model_history = self._bounded_model_history(
            [*compacted_history, AiMessage(role="user", content=context.model_input)]
        )
        context.memory_brief = deterministic_brief
        context.memory_loaded = True
        context.steps.append(AgentStep(step, "MemoryAgent", "READ_MEMORY", f"loaded {len(history)} messages from {source}"))
        return True

    def supervisor_agent(self, step: int, context: AgentContext) -> bool:
        if not context.memory_loaded or context.intent_routed:
            return False
        context.intent = self._classify(context.model_input, context.safety_history)
        context.intent_routed = True
        context.steps.append(AgentStep(step, "SupervisorAgent", "ROUTE_INTENT", f"intent={context.intent.value}"))
        return True

    def knowledge_agent(self, step: int, context: AgentContext) -> bool:
        if not context.intent_routed or context.knowledge_handled or context.intent == IntentType.CHAT:
            return False
        self.knowledge = self.knowledge or KnowledgeService(self.db, self.settings)
        query = self._rewrite_query(context)
        decision = self.knowledge.retrieve_with_confidence(context.model_input, self.settings.knowledge_top_k, rewrite=query)
        context.knowledge_query = query or context.model_input
        context.retrieved_knowledge = decision.results
        context.knowledge_refused = not decision.accepted
        context.knowledge_confidence = decision.confidence
        context.knowledge_refusal_reason = decision.reason
        context.knowledge_handled = True
        context.steps.append(AgentStep(
            step,
            "KnowledgeAgent",
            "RETRIEVE_KNOWLEDGE",
            f"query={query}; retrieved={len(decision.results)}; accepted={decision.accepted}; confidence={decision.confidence}; reason={decision.reason}",
        ))
        return True

    def risk_guardian_agent(self, step: int, context: AgentContext) -> bool:
        if not context.intent_routed or context.risk_assessed:
            return False
        assessment = self.assessment.assess(context.model_input, context.safety_history)
        context.intent, assessment = adjudicate(context.intent, assessment)
        context.knowledge_handled = context.intent != IntentType.CONSULT or assessment.status == "unavailable"
        context.assessment = assessment
        context.risk_level = assessment.risk
        context.risk_assessed = True
        context.steps.append(AgentStep(step, "RiskGuardianAgent", "ASSESS_RISK", f"risk={assessment.risk.value}, emotion={assessment.emotion.value}"))
        return True

    def companion_agent(self, step: int, context: AgentContext) -> bool:
        if not context.intent_routed or context.intent != IntentType.CHAT or context.response_planned:
            return False
        context.risk_level = RiskLevel.LOW
        context.response_agent = "CompanionAgent"
        context.response_plan = "围绕用户当前问题直接、自然地回答。"
        context.response_messages = [
            PromptTemplates.answer_system_prompt(IntentType.CHAT, RiskLevel.LOW, "", context.user.display_name),
            AiMessage(role="system", content=f"当前由 CompanionAgent 负责回复。\n记忆摘要：\n{context.memory_brief}\n回复策略：\n{context.response_plan}"),
            *context.model_history,
        ]
        context.response_planned = True
        context.finished = True
        context.steps.append(AgentStep(step, "CompanionAgent", "PLAN_RESPONSE", "normal companion response planned"))
        return True

    def counselor_agent(self, step: int, context: AgentContext) -> bool:
        if not context.risk_assessed or context.intent == IntentType.CHAT or context.response_planned:
            return False
        context.response_agent = "CounselorAgent"
        context.response_plan = "先共情，再给出具体支持步骤；高风险时优先安全。"
        knowledge_context = "\n\n".join(f"- [{item.source}] {item.content}" for item in context.retrieved_knowledge)
        skill_context = "" if context.risk_level == RiskLevel.HIGH or context.assessment.status == "unavailable" else CareHarborSkillLibrary.response_skill_context(
            context.intent or IntentType.CONSULT,
            context.risk_level,
            context.original_input,
        )
        context.response_messages = [
            PromptTemplates.answer_system_prompt(
                context.intent or IntentType.CONSULT,
                context.risk_level,
                knowledge_context,
                context.user.display_name,
                skill_context,
            ),
            AiMessage(role="system", content=(
                f"当前由 CounselorAgent 负责回复。\n记忆摘要：\n{context.memory_brief}\n"
                f"KnowledgeAgent 检索 query：\n{context.knowledge_query}\n回复策略：\n{context.response_plan}"
                + (
                    f"\n检索置信度不足，必须明确回复：{self.settings.knowledge_confidence_refusal_message}"
                    if context.knowledge_refused else ""
                )
            )),
            *context.model_history,
        ]
        context.response_planned = True
        context.finished = True
        context.steps.append(AgentStep(step, "CounselorAgent", "PLAN_RESPONSE", f"support response planned with risk={context.risk_level.value}"))
        return True

    def _classify(self, text: str, history: list[AiMessage]) -> IntentType:
        lowered = text.lower()
        if has_high_risk_signal(lowered):
            return IntentType.RISK
        if not has_consult_signal(lowered) and any(word in lowered for word in GENERAL_TASK_WORDS):
            return IntentType.CHAT
        try:
            client = self.model_registry.client_for("IntentAgent")
            raw_label = complete_with_options(
                client,
                PromptTemplates.intent_prompt(history, text),
                temperature=0.0,
                max_tokens=16,
            )
            parsed = parse_intent_label(raw_label)
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("SupervisorAgent intent classification fallback (%s): %s", type(exc).__name__, exc)
        return IntentType.CONSULT if has_consult_signal(lowered) else IntentType.CHAT

    def _rewrite_query(self, context: AgentContext) -> str:
        try:
            client = self.model_registry.client_for("KnowledgeAgent")
            query = complete_with_options(
                client,
                [
                    AiMessage(role="system", content="你是 CareHarbor 的 KnowledgeAgent。把学生输入改写成适合检索校园心理知识库的中文查询词，只输出查询词。"),
                    AiMessage(role="user", content=f"记忆摘要：\n{context.memory_brief}\n\n当前输入：\n{context.model_input}"),
                ],
                temperature=0.0,
                max_tokens=64,
            ).strip()
            return query[:120] if query != context.model_input else ""
        except Exception as exc:
            logger.warning("KnowledgeAgent query rewrite fallback (%s): %s", type(exc).__name__, exc)
            return ""

    def _bounded_model_history(self, history: list[AiMessage]) -> list[AiMessage]:
        limit = max(2, self.settings.chat_history_limit * 2)
        if len(history) <= limit:
            return history
        if history[0].role == "system":
            return [history[0], *history[-(limit - 1):]]
        return history[-limit:]

    def _summarize_memory(self, history: list[AiMessage], current_input: str, fallback: str) -> str:
        max_chars = max(120, self.settings.memory_summary_max_chars)
        if not history:
            return "无相关历史记忆。"
        try:
            summary = self.ai.complete([
                AiMessage(role="system", content="你是 CareHarbor 的 MemoryAgent。只输出 1-3 条中文记忆要点，不输出风险等级或诊断。"),
                AiMessage(role="user", content=f"当前输入：\n{current_input}\n\n最近历史：\n{history[-12:]}"),
            ]).strip()
            return summary[:max_chars] or fallback
        except Exception:
            return fallback or "无相关历史记忆。"
