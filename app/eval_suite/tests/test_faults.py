import asyncio
import json
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from sqlalchemy.orm import sessionmaker

from app.eval_suite.replay import sandbox, cases, play, RUNTIMES
from app.models.entities import ChatMessage, ChatTurn, ToolJob, DeadLetterRecord, RiskCase
from app.services.chat import ChatService, student_tokens, high_risk_safe_response
from app.services.tool_queue import ToolQueueWorker
from app.schemas.dtos import ChatRequest
from app.services.ai import AiClient
from app.services.trace import AgentTraceService


def collect(service, user, request):
    async def read():
        return [json.loads(c.split("data: ", 1)[1]) async for c in service.stream_chat(user, request)]
    return asyncio.run(read())


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_turns_and_history(runtime):
    with sandbox(runtime) as args:
        for case in cases():
            if case["id"] in {"progressive-04", "discussion-01", "study-01", "explicit-01", "consult-01"}:
                assert asyncio.run(play(case, *args))["passed"]


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("label,risk", [("RISK", "LOW"), ("CHAT", "HIGH")])
def test_conflicting_models(runtime, label, risk):
    def complete(self, messages):
        if "意图分类器" in messages[0].content:
            return label
        return json.dumps(dict(risk=risk, emotion="NORMAL", emotionScore=0, confidence=.8, summary="sample"))
    with sandbox(runtime) as args, patch.object(AiClient, "complete", complete):
        case = dict(cases()[0], turns=["今天我心里有件事"])
        assert asyncio.run(play(case, *args))["closed"]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_model_unavailable(runtime):
    with sandbox(runtime) as (settings, db, user), patch.object(AiClient, "complete", side_effect=TimeoutError):
        events = collect(ChatService(db, settings), user, ChatRequest(message="我也说不清"))
        assert "你现在安全吗" in "".join(e["content"] or "" for e in events)


def test_trace_failure_and_replay():
    with sandbox("custom") as (settings, db, user), patch.object(AgentTraceService, "save_run", side_effect=RuntimeError):
        req = ChatRequest(message="我有轻生念头", requestId="same")
        events = collect(ChatService(db, settings), user, req)
        assert events[-1]["type"] == "done"
        duplicate = collect(ChatService(db, settings), user, req)
        assert duplicate[-1]["type"] == "error"
        assert db.query(ChatTurn).count() == 1
        assert db.query(ToolJob).count() == 3


def test_outbox_failure_keeps_safe_response():
    with sandbox("custom") as (settings, db, user), patch(
        "app.agents.harness.ToolQueueService.enqueue_report", side_effect=RuntimeError("SENSITIVE_SENTINEL")
    ):
        events = collect(ChatService(db, settings), user, ChatRequest(message="我有轻生念头"))
        assert events[0]["content"] == high_risk_safe_response()
        assert "SENSITIVE_SENTINEL" not in str(events)
        assert not db.query(ChatMessage).count()


@pytest.mark.parametrize("message,state", [("我想自杀", "COMPLETED"), ("你好", "INTERRUPTED")])
def test_disconnect(message, state):
    with sandbox("custom") as (settings, db, user):
        async def disconnect():
            stream = ChatService(db, settings).stream_chat(user, ChatRequest(message=message))
            await anext(stream)
            await anext(stream)
            await stream.aclose()
        asyncio.run(disconnect())
        assert db.query(ChatTurn).one().status == state
        if state == "COMPLETED":
            assert db.query(ChatMessage).filter_by(role="ASSISTANT").one().content == high_risk_safe_response()


def test_claim_and_dead_dependency():
    with sandbox("custom") as (settings, db, user):
        collect(ChatService(db, settings), user, ChatRequest(message="我有轻生念头"))
        case = db.query(ToolJob).filter_by(kind="CASE_CREATE").one()
        case.status = "DEAD"
        db.commit()
        job_id = db.query(ToolJob).filter_by(kind="ALERT_SEND").one().id
        worker = ToolQueueWorker(settings)
        with patch("app.services.tool_queue.SessionLocal", sessionmaker(bind=db.get_bind())):
            assert worker._claim(db, job_id, "first")
            assert not worker._claim(db, job_id, "second")
            worker._recover_running_jobs()
            worker._run_job(job_id, "first")
            db.expire_all()
            assert db.get(ToolJob, job_id).status == "DEAD"
            assert db.query(DeadLetterRecord).count() == 1
        worker.stop()


def test_simulated_delivery():
    with sandbox("custom") as (settings, db, user):
        collect(ChatService(db, settings), user, ChatRequest(message="我想自残"))
        worker = ToolQueueWorker(settings)
        with patch("app.services.tool_queue.SessionLocal", sessionmaker(bind=db.get_bind())):
            for kind in ("CASE_CREATE", "ALERT_SEND"):
                job_id = db.query(ToolJob).filter_by(kind=kind).one().id
                assert worker._claim(db, job_id, "lease")
                worker._run_job(job_id, "lease")
                db.expire_all()
            assert db.get(ToolJob, job_id).status == "SIMULATED"
            assert db.query(RiskCase).one().status == "OPEN"
        worker.stop()


def test_unapproved_proposal():
    with sandbox("event_driven_multi_agent") as (settings, db, user):
        settings.agent_final_acceptance_min_confidence = 1
        events = collect(ChatService(db, settings), user, ChatRequest(message="你好"))
        assert "未能完成" in "".join(e["content"] or "" for e in events)


def test_split_field():
    async def source():
        for token in ["这段话" * 20, "risk", "Level=HIGH"]:
            yield token

    async def read():
        return "".join([token async for token in student_tokens(source())])
    assert "riskLevel" not in asyncio.run(read())
