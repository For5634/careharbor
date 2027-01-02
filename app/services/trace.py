
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from app.agents.runtime import AgentRunResult
from app.models.entities import AgentRunTrace, ChatSession, UserAccount


class AgentTraceService:
    def __init__(self, db: Session):
        self.db = db

    def save_run(
        self,
        user: UserAccount,
        session: ChatSession,
        original_input: str,
        sanitized_input: str,
        memory_brief: str,
        agent_run: AgentRunResult,
        report_id: int | None,
    ) -> AgentRunTrace:
        trace = AgentRunTrace(
            user_id=user.id,
            session_id=session.id,
            report_id=report_id,
            intent=agent_run.intent.value,
            risk_level=agent_run.risk_level.value,
            original_input=original_input,
            sanitized_input=sanitized_input,
            memory_brief=memory_brief,
            agent_steps_json=_json(_agent_steps_with_collaboration(agent_run)),
            retrieved_knowledge_json=_json(_compact_retrieved_knowledge(agent_run.retrieved_knowledge)),
            response_messages_json=_json(_compact_messages(agent_run.response_messages)),
            assessment_json=_json(agent_run.assessment or {}),
        )
        self.db.add(trace)
        self.db.commit()
        self.db.refresh(trace)
        return trace

    def append_stream_telemetry(self, trace_id: int | None, stream_telemetry: dict[str, Any]) -> None:
        if not trace_id or not stream_telemetry:
            return
        trace = self.db.get(AgentRunTrace, trace_id)
        if trace is None:
            return
        try:
            entries = json.loads(trace.agent_steps_json or "[]")
            if not isinstance(entries, list):
                entries = []
        except json.JSONDecodeError:
            entries = []
        entries = [item for item in entries if not (isinstance(item, dict) and item.get("kind") == "stream_telemetry")]
        entries.append({"kind": "stream_telemetry", **_to_jsonable(stream_telemetry)})
        trace.agent_steps_json = _json(entries)
        self.db.add(trace)
        self.db.commit()


def _json(value: Any) -> str:
    return json.dumps(_to_jsonable(value), ensure_ascii=False, default=str)


def _clip_str(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _compact_retrieved_knowledge(items: list[Any]) -> list[dict[str, Any]]:
    compacted = []
    for item in items or []:
        data = _to_jsonable(item)
        if isinstance(data, dict):
            data = dict(data)
            if "content" in data:
                data["content"] = _clip_str(data["content"], 2000)
            compacted.append(data)
    return compacted


def _compact_messages(messages: list[Any]) -> list[dict[str, Any]]:
    compacted = []
    for message in (messages or [])[-24:]:
        data = _to_jsonable(message)
        if isinstance(data, dict):
            data = dict(data)
            if "content" in data:
                data["content"] = _clip_str(data["content"], 4000)
            compacted.append(data)
    return compacted


def _compact_artifact_payload(payload: Any) -> Any:
    """Avoid 3-4x duplication of large RAG chunks, skills, and prompt arrays inside agent_steps_json."""
    if not isinstance(payload, dict):
        return _to_jsonable(payload)
    summary: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "retrievedKnowledge" and isinstance(value, (list, tuple)):
            sources = []
            for item in value[:5]:
                src = getattr(item, "source", None) if not isinstance(item, dict) else item.get("source")
                if src:
                    sources.append(str(src))
            summary["retrievedKnowledgeCount"] = len(value)
            summary["retrievedSources"] = sources
        elif key == "messages" and isinstance(value, (list, tuple)):
            total_chars = sum(
                len(str(getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")))
                for m in value
            )
            summary["messageCount"] = len(value)
            summary["messageChars"] = total_chars
        elif key == "modelHistory" and isinstance(value, (list, tuple)):
            summary["modelHistoryCount"] = len(value)
        elif key == "skillContext" and isinstance(value, str):
            summary["skillContextChars"] = len(value)
            if value:
                summary["skillContextPreview"] = _clip_str(value, 240)
        elif key == "memoryBrief" and isinstance(value, str):
            summary[key] = _clip_str(value, 600)
        else:
            raw = _to_jsonable(value)
            if isinstance(raw, str):
                summary[key] = _clip_str(raw, 800)
            else:
                summary[key] = raw
    return summary


def _summarize_llm_telemetry(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    calls = []
    prompt_total = 0
    completion_total = 0
    latency_total = 0.0
    estimated_any = False
    for rec in records:
        usage = rec.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        lat = float(rec.get("latency_ms", 0.0) or 0.0)
        if usage.get("estimated"):
            estimated_any = True
        prompt_total += p_tok
        completion_total += c_tok
        latency_total += lat
        calls.append(
            {
                "agent": rec.get("agent", ""),
                "provider": rec.get("provider", ""),
                "model": rec.get("model", ""),
                "mode": rec.get("mode", "complete"),
                "status": rec.get("status", "ok"),
                "attempts": int(rec.get("attempts", 1) or 1),
                "latencyMs": round(lat, 2),
                "promptTokens": p_tok,
                "completionTokens": c_tok,
                "totalTokens": p_tok + c_tok,
                "estimated": bool(usage.get("estimated", False)),
            }
        )
    return {
        "kind": "llm_telemetry",
        "callCount": len(calls),
        "totalPromptTokens": prompt_total,
        "totalCompletionTokens": completion_total,
        "totalTokens": prompt_total + completion_total,
        "totalLatencyMs": round(latency_total, 2),
        "estimated": estimated_any,
        "calls": calls,
    }


def _agent_steps_with_collaboration(agent_run: AgentRunResult) -> list[Any]:
    entries: list[Any] = [*agent_run.steps]
    entries.extend(
        {
            "kind": "agent_event",
            "type": getattr(event.type, "value", event.type),
            "actor": event.actor,
            "taskId": event.task_id,
            "artifactId": event.artifact_id,
            "message": _clip_str(event.message, 400),
            "metadata": event.metadata,
        }
        for event in agent_run.collaboration_events
    )
    entries.extend(
        {
            "kind": "agent_task",
            "id": task.id,
            "title": task.title,
            "status": getattr(task.status, "value", task.status),
            "priority": getattr(task.priority, "value", task.priority),
            "requiredCapabilities": sorted(task.required_capabilities),
            "claimedBy": list(task.claimed_by),
            "createdBy": task.created_by,
            "metadata": task.metadata,
        }
        for task in agent_run.collaboration_tasks
    )
    entries.extend(
        {
            "kind": "agent_artifact",
            "id": artifact.id,
            "owner": artifact.owner,
            "artifactKind": artifact.kind,
            "confidence": artifact.confidence,
            "taskId": artifact.task_id,
            "metadata": artifact.metadata,
            "payload": _compact_artifact_payload(artifact.payload),
        }
        for artifact in agent_run.collaboration_artifacts
    )
    llm_summary = _summarize_llm_telemetry(getattr(agent_run, "llm_telemetry", None) or [])
    if llm_summary is not None:
        entries.append(llm_summary)
    return entries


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
