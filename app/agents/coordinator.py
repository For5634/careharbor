from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

from app.agents.autonomous import CoordinatorAgent
from app.agents.events import (
    AgentEvent,
    AgentEventType,
    AgentTask,
    CollaborationBlackboard,
    PRIORITY_ORDER,
    TaskPriority,
)
from app.agents.registry import AgentCapability, AgentRegistry
from app.core.config import Settings
from app.core.enums import IntentType, RiskLevel
from app.services.ai import has_high_risk_signal

_DB_TOOL_PERMISSIONS = frozenset({"mysql.messages", "rag.retrieve", "db.read", "db.write"})
_SERIAL_TASK_KINDS = frozenset({"context", "response_proposal", "response", "safety_review"})


class EventDrivenCoordinator:
    """Claim-based coordinator.

    This class owns budgets and acceptance policy. It does not encode an agent
    chain; all worker execution comes from agents claiming open tasks.
    """

    def __init__(self, registry: AgentRegistry, coordinator_agent: CoordinatorAgent, settings: Settings):
        self.registry = registry
        self.coordinator_agent = coordinator_agent
        self.settings = settings
        self.max_rounds = int(getattr(settings, "agent_max_rounds", 8))
        self.max_claims_per_round = int(getattr(settings, "agent_max_claims_per_round", 4))
        self.max_claims_per_agent = int(getattr(settings, "agent_max_claims_per_agent", 3))
        self.final_min_confidence = float(getattr(settings, "agent_final_acceptance_min_confidence", 0.6))
        self.parallel_claims_enabled = bool(getattr(settings, "agent_parallel_claims_enabled", True))

    def run(self, board: CollaborationBlackboard) -> CollaborationBlackboard:
        board = self._ensure_root_task(board)
        claim_counts: dict[str, int] = defaultdict(int)
        for round_number in range(1, self.max_rounds + 1):
            board = board.append_event(
                AgentEvent(
                    type=AgentEventType.ROUND_STARTED,
                    actor=self.coordinator_agent.name,
                    message=f"round={round_number}",
                    metadata={"round": round_number},
                )
            )
            board = self._derive_missing_work(board)
            board = self._try_accept_final(board)
            if board.final_artifact_id:
                return board
            candidates = self._claim_candidates(board, claim_counts)
            if not candidates:
                board = self._derive_missing_work(board, force_response=True)
                candidates = self._claim_candidates(board, claim_counts)
                if not candidates:
                    break
            for group in self._partition_candidates(candidates):
                if len(group) > 1:
                    board = self._execute_parallel_group(board, group, claim_counts)
                else:
                    task, candidate = group[0]
                    board = self._execute_single(board, task, candidate, claim_counts)
            board = self._derive_missing_work(board)
            board = self._try_accept_final(board)
            if board.final_artifact_id:
                return board
        return board.append_event(
            AgentEvent(
                type=AgentEventType.BUDGET_EXHAUSTED,
                actor=self.coordinator_agent.name,
                message="event-driven agent budget exhausted before final acceptance",
            )
        )

    def _is_parallel_safe(self, task: AgentTask, agent) -> bool:
        explicit = getattr(agent, "parallel_safe", None)
        if explicit is False:
            return False
        if str(task.metadata.get("kind", "")).lower() in _SERIAL_TASK_KINDS:
            return False
        profile = getattr(agent, "profile", None)
        if profile is None:
            return False
        if AgentCapability.CONTEXT in getattr(profile, "capabilities", frozenset()):
            return False
        if _DB_TOOL_PERMISSIONS & set(getattr(profile, "tool_permissions", frozenset())):
            return False
        return True if explicit is True else True

    def _partition_candidates(self, candidates: list[tuple[AgentTask, object]]) -> list[list[tuple[AgentTask, object]]]:
        if not self.parallel_claims_enabled or len(candidates) <= 1:
            return [[item] for item in candidates]
        groups: list[list[tuple[AgentTask, object]]] = []
        current_parallel: list[tuple[AgentTask, object]] = []
        for task, candidate in candidates:
            if self._is_parallel_safe(task, candidate.agent):
                current_parallel.append((task, candidate))
            else:
                if current_parallel:
                    groups.append(current_parallel)
                    current_parallel = []
                groups.append([(task, candidate)])
        if current_parallel:
            groups.append(current_parallel)
        return groups

    def _release_failed_task(
        self,
        board: CollaborationBlackboard,
        claimed_task: AgentTask,
        agent_name: str,
        exc: Exception,
        *,
        parallel: bool,
    ) -> CollaborationBlackboard:
        return board.update_task(claimed_task.reopen()).append_event(
            AgentEvent(
                type=AgentEventType.TASK_RELEASED,
                actor=agent_name,
                task_id=claimed_task.id,
                message=f"agent execution failed: {type(exc).__name__}",
                metadata={"errorType": type(exc).__name__, "parallel": parallel},
            )
        )

    def _execute_single(
        self,
        board: CollaborationBlackboard,
        task: AgentTask,
        candidate,
        claim_counts: dict[str, int],
    ) -> CollaborationBlackboard:
        current_task = board.tasks.get(task.id, task)
        if current_task not in board.open_tasks():
            return board
        try:
            decision = candidate.agent.decide(current_task, board)
        except Exception as exc:
            logger.warning("Agent %s decide() failed (%s): %s", candidate.agent.profile.name, type(exc).__name__, exc)
            return board
        if not decision.claim:
            return board
        agent_name = candidate.agent.profile.name
        claimed_task = current_task.claim(agent_name)
        board = board.update_task(claimed_task).append_event(
            AgentEvent(
                type=AgentEventType.TASK_CLAIMED,
                actor=agent_name,
                task_id=task.id,
                message=decision.reason,
                metadata={"confidence": decision.confidence},
            )
        )
        started_at = time.perf_counter()
        try:
            result = candidate.agent.act(claimed_task, board)
        except Exception as exc:
            board = self._release_failed_task(board, claimed_task, agent_name, exc, parallel=False)
            claim_counts[agent_name] += 1
            return board
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        board = board.apply_turn_result(
            claimed_task,
            agent_name,
            result,
            duration_ms=duration_ms,
            parallel=False,
        )
        claim_counts[agent_name] += 1
        return board

    def _execute_parallel_group(
        self,
        board: CollaborationBlackboard,
        group: list[tuple[AgentTask, object]],
        claim_counts: dict[str, int],
    ) -> CollaborationBlackboard:
        ready: list[tuple[AgentTask, object, object]] = []
        open_task_ids = {t.id for t in board.open_tasks()}
        for task, candidate in group:
            current_task = board.tasks.get(task.id, task)
            if current_task.id not in open_task_ids:
                continue
            try:
                decision = candidate.agent.decide(current_task, board)
            except Exception as exc:
                logger.warning("Agent %s decide() failed (%s): %s", candidate.agent.profile.name, type(exc).__name__, exc)
                continue
            if not decision.claim:
                continue
            ready.append((current_task, candidate, decision))
        if not ready:
            return board

        is_parallel = len(ready) > 1
        confirmed: list[tuple[AgentTask, object]] = []
        for current_task, candidate, decision in ready:
            agent_name = candidate.agent.profile.name
            claimed_task = current_task.claim(agent_name)
            claim_meta = {"confidence": decision.confidence}
            if is_parallel:
                claim_meta["parallel"] = True
            board = board.update_task(claimed_task).append_event(
                AgentEvent(
                    type=AgentEventType.TASK_CLAIMED,
                    actor=agent_name,
                    task_id=current_task.id,
                    message=decision.reason,
                    metadata=claim_meta,
                )
            )
            confirmed.append((claimed_task, candidate))

        if not is_parallel:
            claimed_task, candidate = confirmed[0]
            agent_name = candidate.agent.profile.name
            started_at = time.perf_counter()
            try:
                result = candidate.agent.act(claimed_task, board)
            except Exception as exc:
                board = self._release_failed_task(board, claimed_task, agent_name, exc, parallel=False)
                claim_counts[agent_name] += 1
                return board
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            board = board.apply_turn_result(
                claimed_task,
                agent_name,
                result,
                duration_ms=duration_ms,
                parallel=False,
            )
            claim_counts[agent_name] += 1
            return board

        snapshot_board = board
        worker_timeout = max(5.0, float(getattr(self.settings, "agent_parallel_worker_timeout_seconds", 65.0)))

        def _run_act(claimed_task: AgentTask, candidate):
            started_at = time.perf_counter()
            result = candidate.agent.act(claimed_task, snapshot_board)
            duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            return result, duration_ms

        max_workers = min(len(confirmed), max(1, self.max_claims_per_round))
        executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="careharbor-agent")
        timed_out = False
        outcomes: list[tuple[AgentTask, object, object | None, float | None, Exception | None]] = []
        try:
            futures = [
                (claimed_task, candidate, executor.submit(_run_act, claimed_task, candidate))
                for claimed_task, candidate in confirmed
            ]
            deadline = time.monotonic() + worker_timeout
            for claimed_task, candidate, future in futures:
                remaining = max(0.01, deadline - time.monotonic())
                try:
                    result, duration_ms = future.result(timeout=remaining)
                    outcomes.append((claimed_task, candidate, result, duration_ms, None))
                except Exception as exc:
                    if isinstance(exc, TimeoutError):
                        timed_out = True
                        future.cancel()
                    outcomes.append((claimed_task, candidate, None, None, exc))
        finally:
            executor.shutdown(wait=not timed_out, cancel_futures=timed_out)

        for claimed_task, candidate, result, duration_ms, exc in outcomes:
            agent_name = candidate.agent.profile.name
            if exc is not None:
                board = self._release_failed_task(board, claimed_task, agent_name, exc, parallel=True)
            else:
                board = board.apply_turn_result(
                    claimed_task,
                    agent_name,
                    result,
                    duration_ms=duration_ms,
                    parallel=True,
                )
            claim_counts[agent_name] += 1
        return board

    def _ensure_root_task(self, board: CollaborationBlackboard) -> CollaborationBlackboard:
        if board.tasks:
            return board
        root = self.coordinator_agent.root_task(board)
        return board.add_task(root).append_event(
            AgentEvent(type=AgentEventType.TASK_CREATED, actor=self.coordinator_agent.name, task_id=root.id, message=root.title)
        )

    def _derive_missing_work(self, board: CollaborationBlackboard, force_response: bool = False) -> CollaborationBlackboard:
        board = self._ensure_task_for_missing_artifact(
            board,
            artifact_kind="intent",
            task_id="task:understand",
            title="Understand user turn",
            capability=AgentCapability.UNDERSTANDING,
            priority=TaskPriority.HIGH,
            condition=board.user_input != "",
        )
        board = self._ensure_task_for_missing_artifact(
            board,
            artifact_kind="risk",
            task_id="task:assess-safety",
            title="Assess safety risk",
            capability=AgentCapability.SAFETY,
            priority=TaskPriority.CRITICAL if _hard_high_risk(board.user_input) else TaskPriority.HIGH,
            condition=board.user_input != "",
        )
        intent = _intent_value(board)
        risk = _risk_value(board)
        needs_context = intent in {IntentType.CONSULT, IntentType.RISK} or risk in {RiskLevel.MEDIUM, RiskLevel.HIGH}
        board = self._ensure_task_for_missing_artifact(
            board,
            artifact_kind="context",
            task_id="task:gather-context",
            title="Gather contextual evidence",
            capability=AgentCapability.CONTEXT,
            priority=TaskPriority.CRITICAL if risk == RiskLevel.HIGH else TaskPriority.NORMAL,
            condition=needs_context,
        )
        has_response = board.latest_artifact("response_proposal") is not None
        can_request_response = force_response or (
            board.latest_artifact("intent") is not None
            and board.latest_artifact("risk") is not None
            and (not needs_context or board.latest_artifact("context") is not None or risk == RiskLevel.HIGH)
        )
        board = self._ensure_task_for_missing_artifact(
            board,
            artifact_kind="response_proposal",
            task_id="task:propose-response",
            title="Propose candidate response",
            capability=AgentCapability.RESPONSE,
            priority=TaskPriority.CRITICAL if risk == RiskLevel.HIGH else TaskPriority.HIGH,
            condition=can_request_response and not has_response,
        )
        response = board.latest_artifact("response_proposal")
        review = board.latest_artifact("safety_review")
        critique = board.latest_artifact("critique")
        if response and (review is None or review.metadata.get("responseArtifactId") != response.id):
            board = self._ensure_task(
                board,
                AgentTask(
                    id=f"task:review-response:{response.id}",
                    title="Review candidate response safety",
                    description="Safety review is required before final acceptance.",
                    priority=TaskPriority.CRITICAL if risk == RiskLevel.HIGH else TaskPriority.HIGH,
                    required_capabilities=frozenset({AgentCapability.SAFETY.value}),
                    created_by=self.coordinator_agent.name,
                    metadata={"kind": "safety_review", "responseArtifactId": response.id},
                ),
            )
        if critique and critique.payload.get("approved") is False:
            board = self._ensure_task(
                board,
                AgentTask(
                    id=f"task:revise-response:{critique.payload.get('responseArtifactId')}",
                    title="Revise response after critique",
                    description=str(critique.payload.get("reason", "Safety critique requested revision.")),
                    priority=TaskPriority.CRITICAL,
                    required_capabilities=frozenset({AgentCapability.RESPONSE.value}),
                    created_by=self.coordinator_agent.name,
                    metadata={"kind": "response", "revisionOf": critique.payload.get("responseArtifactId", "")},
                ),
            )
        return board

    def _ensure_task_for_missing_artifact(
        self,
        board: CollaborationBlackboard,
        artifact_kind: str,
        task_id: str,
        title: str,
        capability: AgentCapability,
        priority: TaskPriority,
        condition: bool,
    ) -> CollaborationBlackboard:
        if not condition or board.latest_artifact(artifact_kind) is not None:
            return board
        return self._ensure_task(
            board,
            AgentTask(
                id=task_id,
                title=title,
                description=board.user_input,
                priority=priority,
                required_capabilities=frozenset({capability.value}),
                created_by=self.coordinator_agent.name,
                metadata={"kind": artifact_kind},
            ),
        )

    def _ensure_task(self, board: CollaborationBlackboard, task: AgentTask) -> CollaborationBlackboard:
        if task.id in board.tasks:
            return board
        return board.add_task(task).append_event(
            AgentEvent(type=AgentEventType.TASK_CREATED, actor=self.coordinator_agent.name, task_id=task.id, message=task.title)
        )

    def _claim_candidates(self, board: CollaborationBlackboard, claim_counts: dict[str, int]):
        if self.max_claims_per_round <= 0:
            return []
        selected = []
        task_candidates = []
        for task in board.open_tasks():
            if task.metadata.get("kind") == "root" and len(board.tasks) > 1:
                continue
            for candidate in self.registry.candidate_decisions_for(task, board):
                if claim_counts[candidate.agent.profile.name] >= self.max_claims_per_agent:
                    continue
                task_candidates.append((task, candidate))
        task_candidates.sort(
            key=lambda item: (
                PRIORITY_ORDER[item[0].priority],
                item[1].decision.confidence,
                item[1].agent.profile.name,
            ),
            reverse=True,
        )
        seen = set()
        selected_agents = set()
        for task, candidate in task_candidates:
            key = task.id
            if key in seen or candidate.agent.profile.name in selected_agents:
                continue
            selected.append((task, candidate))
            seen.add(key)
            selected_agents.add(candidate.agent.profile.name)
            if len(selected) >= self.max_claims_per_round:
                break
        return selected

    def _try_accept_final(self, board: CollaborationBlackboard) -> CollaborationBlackboard:
        if board.final_artifact_id:
            return board
        response = board.latest_artifact("response_proposal")
        review = board.latest_artifact("safety_review")
        if response is None or review is None:
            return board
        if review.metadata.get("responseArtifactId") != response.id:
            return board
        if not review.payload.get("approved"):
            return board
        if response.confidence < self.final_min_confidence:
            return board
        reason = "accepted after autonomous response proposal and SafetyAgent approval"
        self.coordinator_agent.remember_acceptance(response.id, reason)
        return board.accept_final(response.id, self.coordinator_agent.name, reason)


def _intent_value(board: CollaborationBlackboard) -> IntentType:
    artifact = board.latest_artifact("intent")
    if artifact:
        try:
            return IntentType(str(artifact.payload.get("intent", IntentType.CHAT.value)).upper())
        except ValueError:
            return IntentType.CHAT
    if _hard_high_risk(board.user_input):
        return IntentType.RISK
    return IntentType.CHAT


def _risk_value(board: CollaborationBlackboard) -> RiskLevel:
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


def _hard_high_risk(text: str) -> bool:
    return has_high_risk_signal(text or "")
