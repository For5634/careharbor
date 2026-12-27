from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid

from alembic import command
from alembic.config import Config
import redis
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.agents.autonomous import AgentPrivateMemory
from app.core.config import Settings
from app.core.enums import RiskCaseStatus, ToolJobStatus
from app.models.entities import (
    AgentRunTrace,
    AlertRecord,
    ChatMessage,
    ChatSession,
    DeadLetterRecord,
    PsychologicalReport,
    RiskCase,
    ToolJob,
    UserAccount,
)
from app.schemas.dtos import ChatRequest
from app.services.ai import AiMessage
from app.services.chat import high_risk_safe_response, managed_chat_stream
from app.services.memory import RedisShortTermMemoryStore, close_redis_memory_clients, verified_history
from app.services.tool_queue import ToolJobConflictError, ToolQueueService
from app.services.tools import ToolOrchestrationService

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = os.environ.get("CAREHARBOR_INTEGRATION_TESTS", "").strip().lower() in {"1", "true", "yes"}
MYSQL_URL = os.environ.get("INTEGRATION_DATABASE_URL") or os.environ.get("DATABASE_URL", "")
REDIS_URL = os.environ.get("INTEGRATION_REDIS_URL") or os.environ.get("REDIS_URL", "")


def _mysql_engine_or_skip(test_case: unittest.TestCase):
    if not MYSQL_URL.lower().startswith("mysql"):
        if REQUIRED:
            test_case.fail(f"CAREHARBOR_INTEGRATION_TESTS=1 requires a MySQL DATABASE_URL, got: {MYSQL_URL!r}")
        test_case.skipTest("MySQL DATABASE_URL not configured")
    engine = create_engine(MYSQL_URL, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        engine.dispose()
        if REQUIRED:
            test_case.fail(f"MySQL unreachable while CAREHARBOR_INTEGRATION_TESTS=1: {exc}")
        test_case.skipTest(f"MySQL unreachable: {exc}")
    return engine


def _redis_client_or_skip(test_case: unittest.TestCase) -> redis.Redis:
    url = REDIS_URL or "redis://127.0.0.1:6379/15"
    client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1.5, socket_timeout=1.5)
    try:
        client.ping()
    except Exception as exc:
        client.close()
        if REQUIRED:
            test_case.fail(f"Redis unreachable while CAREHARBOR_INTEGRATION_TESTS=1 ({url}): {exc}")
        test_case.skipTest(f"Redis unreachable: {exc}")
    return client


def _alembic_cfg(url: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


class MySqlRedisIntegrationTests(unittest.TestCase):
    def tearDown(self):
        close_redis_memory_clients()

    def test_mysql_alembic_mediumtext_and_large_trace_persistence(self):
        engine = _mysql_engine_or_skip(self)
        try:
            cfg = _alembic_cfg(MYSQL_URL)
            command.downgrade(cfg, "base")
            command.upgrade(cfg, "head")

            with engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT COLUMN_NAME, DATA_TYPE
                        FROM INFORMATION_SCHEMA.COLUMNS
                        WHERE TABLE_SCHEMA = DATABASE()
                          AND TABLE_NAME = 'agent_run_traces'
                          AND COLUMN_NAME IN (
                            'agent_steps_json',
                            'retrieved_knowledge_json',
                            'response_messages_json',
                            'assessment_json'
                          )
                        """
                    )
                ).fetchall()
            types_by_col = {col: dtype.lower() for col, dtype in rows}
            self.assertEqual(len(types_by_col), 4)
            for col, dtype in types_by_col.items():
                self.assertEqual(dtype, "mediumtext", f"Expected MEDIUMTEXT on {col}, got {dtype}")

            # Persist a 120 KiB payload (> 64 KiB MySQL TEXT limit) into agent_steps_json
            large_payload = json.dumps([{"actor": "TraceLoadTest", "detail": "X" * 120_000}])
            with Session(engine) as db:
                user = UserAccount(
                    username=f"it_trace_{uuid.uuid4().hex[:8]}",
                    display_name="Integration Trace User",
                    password_hash="unused",
                    roles_csv="ROLE_USER",
                )
                db.add(user)
                db.flush()
                sess = ChatSession(user_id=user.id, public_id=f"it-sess-{uuid.uuid4().hex[:8]}", title="IT")
                db.add(sess)
                db.flush()
                trace = AgentRunTrace(
                    user_id=user.id,
                    session_id=sess.id,
                    intent="CONSULT",
                    risk_level="LOW",
                    original_input="hello",
                    sanitized_input="hello",
                    agent_steps_json=large_payload,
                )
                db.add(trace)
                db.commit()
                loaded = db.get(AgentRunTrace, trace.id)
                self.assertIsNotNone(loaded)
                self.assertEqual(len(loaded.agent_steps_json), len(large_payload))
        finally:
            engine.dispose()

    def test_mysql_row_locks_prevent_case_downgrade_and_duplicate_dlq_retry(self):
        engine = _mysql_engine_or_skip(self)
        try:
            command.upgrade(_alembic_cfg(MYSQL_URL), "head")
            factory = sessionmaker(engine, expire_on_commit=False)
            with tempfile.TemporaryDirectory() as tmpdir:
                settings = Settings(
                    _env_file=None,
                    database_url=MYSQL_URL,
                    excel_path=str(Path(tmpdir) / "it-ledger.xlsx"),
                    alert_email_delivery_mode="log",
                    tool_queue_enabled=True,
                )
                with factory() as db:
                    user = UserAccount(
                        username=f"it_lock_{uuid.uuid4().hex[:8]}",
                        display_name="Lock Student",
                        password_hash="unused",
                        roles_csv="ROLE_USER",
                    )
                    db.add(user)
                    db.flush()
                    sess = ChatSession(user_id=user.id, public_id=f"it-lock-{uuid.uuid4().hex[:8]}", title="Lock")
                    db.add(sess)
                    db.flush()
                    report = PsychologicalReport(
                        user_id=user.id,
                        session_id=sess.id,
                        content="high risk",
                        intent="RISK",
                        emotion="HIGH_RISK",
                        emotion_score=4.0,
                        risk_level="HIGH",
                        confidence=0.98,
                        summary="high risk",
                    )
                    db.add(report)
                    db.commit()
                    report_id = report.id

                # Concurrent create_case across 4 MySQL sessions must converge to a single unique RiskCase
                def _create_case(_):
                    with factory() as s:
                        rep = s.get(PsychologicalReport, report_id)
                        return ToolOrchestrationService(s, settings).create_case(rep).id

                with ThreadPoolExecutor(max_workers=4) as pool:
                    case_ids = list(pool.map(_create_case, range(4)))
                self.assertEqual(len(set(case_ids)), 1)
                case_id = case_ids[0]

                # Acknowledge, then concurrently send_case_alert in SMTP mode across 4 MySQL sessions:
                # under InnoDB REPEATABLE READ, SMTP must be sent exactly once and ACKNOWLEDGED must never regress.
                with factory() as s:
                    ToolOrchestrationService(s, settings).acknowledge_case(case_id, "admin", "已电话联系辅导员")

                smtp_settings = Settings(
                    _env_file=None,
                    database_url=MYSQL_URL,
                    excel_path=str(Path(tmpdir) / "it-ledger.xlsx"),
                    alert_email_delivery_mode="smtp",
                    smtp_host="smtp.example.com",
                    smtp_use_tls=True,
                    alert_email_from="alerts@example.com",
                    alert_email_to="duty@example.com",
                    tool_queue_enabled=True,
                )
                send_calls = {"count": 0}

                def _fake_smtp_send(self_svc, rep, risk_case):
                    send_calls["count"] += 1

                def _send_alert(_):
                    with factory() as s:
                        case = s.get(RiskCase, case_id)
                        return ToolOrchestrationService(s, smtp_settings).send_case_alert(case).id

                from unittest.mock import patch

                with patch.object(ToolOrchestrationService, "_send_alert_email", _fake_smtp_send):
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        alert_ids = list(pool.map(_send_alert, range(4)))

                self.assertEqual(send_calls["count"], 1)
                self.assertEqual(len(set(alert_ids)), 1)
                with factory() as s:
                    refreshed = s.get(RiskCase, case_id)
                    self.assertEqual(refreshed.status, RiskCaseStatus.ACKNOWLEDGED.value)
                    alerts = s.query(AlertRecord).filter_by(report_id=report_id).all()
                    self.assertEqual(len(alerts), 1)

                # Verify dead-letter retry under MySQL FOR UPDATE rejects duplicate active retries cleanly
                with factory() as s:
                    dead_job = ToolJob(
                        report_id=report_id,
                        kind="ALERT_SEND",
                        status=ToolJobStatus.DEAD.value,
                        attempts=3,
                        max_attempts=3,
                        last_error="smtp timeout",
                    )
                    s.add(dead_job)
                    s.flush()
                    dlq = DeadLetterRecord(
                        job_id=dead_job.id,
                        report_id=report_id,
                        kind="ALERT_SEND",
                        reason="smtp timeout",
                        payload="{}",
                    )
                    s.add(dlq)
                    s.commit()
                    dlq_id = dlq.id

                with factory() as s:
                    retried = ToolQueueService(s, settings).retry_dead_letter(dlq_id, actor="admin")
                    self.assertEqual(retried.status, ToolJobStatus.PENDING.value)
                with factory() as s:
                    with self.assertRaises(ToolJobConflictError):
                        ToolQueueService(s, settings).retry_dead_letter(dlq_id, actor="admin")
        finally:
            engine.dispose()

    def test_real_redis_memory_reconciliation_and_private_agent_isolation(self):
        rclient = _redis_client_or_skip(self)
        engine = _mysql_engine_or_skip(self)
        url = REDIS_URL or "redis://127.0.0.1:6379/15"
        try:
            command.upgrade(_alembic_cfg(MYSQL_URL), "head")
            settings = Settings(
                _env_file=None,
                database_url=MYSQL_URL,
                redis_url=url,
                redis_memory_ttl_seconds=300,
                ai_provider="mock",
                agent_framework="event_driven_multi_agent",
                knowledge_vector_enabled=False,
                tool_queue_enabled=True,
                alert_email_delivery_mode="log",
            )
            store = RedisShortTermMemoryStore(settings)
            sid = f"it-redis-{uuid.uuid4().hex[:8]}"
            store.append(sid, "USER", "我的电话是13812345678，最近很焦虑")
            cached = store.load_recent(sid)
            self.assertEqual(len(cached), 1)
            self.assertIn("[已脱敏]", cached[0].content)
            self.assertNotIn("13812345678", cached[0].content)
            ttl = rclient.ttl(f"careharbor:short-term-memory:{sid}")
            self.assertGreater(ttl, 0)

            # Verify AgentPrivateMemory isolates keys per agent
            private_mem = AgentPrivateMemory(settings, store=store)
            private_mem.append("SafetyAgent", sid, "safety-note-alpha")
            private_mem.append("UnderstandingAgent", sid, "intent-note-beta")
            self.assertEqual([m.content for m in private_mem.load("SafetyAgent", sid)], ["safety-note-alpha"])
            self.assertEqual([m.content for m in private_mem.load("UnderstandingAgent", sid)], ["intent-note-beta"])

            # Verify DB-vs-Redis reconciliation via verified_history and end-to-end managed_chat_stream
            with Session(engine) as db:
                user = UserAccount(
                    username=f"it_stream_{uuid.uuid4().hex[:8]}",
                    display_name="Stream Student",
                    password_hash="unused",
                    roles_csv="ROLE_USER",
                )
                db.add(user)
                db.flush()
                sess = ChatSession(user_id=user.id, public_id=sid, title="Redis Sync")
                db.add(sess)
                db.flush()
                db.add(ChatMessage(user_id=user.id, session_id=sess.id, role="USER", content="第一条消息"))
                db.add(ChatMessage(user_id=user.id, session_id=sess.id, role="ASSISTANT", content="收到"))
                db.commit()
                reconciled = verified_history(db, sess, store, settings)
                self.assertEqual(
                    reconciled,
                    [AiMessage(role="user", content="第一条消息"), AiMessage(role="assistant", content="收到")],
                )
                user_id = user.id

            async def _run_high_risk():
                req = ChatRequest(
                    sessionId=None,
                    message="我真的不想活了，今晚想自杀",
                    requestId=f"it-hr-{uuid.uuid4().hex[:8]}",
                )
                return [
                    json.loads(chunk.split("data: ", 1)[1])
                    async for chunk in managed_chat_stream(engine, user_id, req, settings)
                ]

            events = asyncio.run(_run_high_risk())
            self.assertEqual(events[0]["type"], "meta")
            self.assertEqual(events[-1]["type"], "done")
            answer = "".join(e.get("content", "") for e in events if e["type"] == "token")
            self.assertEqual(answer, high_risk_safe_response())
            stream_sid = events[0]["sessionId"]
            redis_msgs = store.load_recent(stream_sid)
            self.assertGreaterEqual(len(redis_msgs), 2)

            # Verify cross-worker Bearer token revocation persisted in real Redis with positive TTL
            import time
            from app.core.security import TokenRevocationStore

            rev_store = TokenRevocationStore()
            test_jti = f"it-jti-{uuid.uuid4().hex[:12]}"
            rev_store.revoke(test_jti, expires_at=time.time() + 120.0, settings=settings)
            rev_store.reset()  # Clear local in-memory cache to prove lookup hits real Redis
            self.assertTrue(rev_store.is_revoked(test_jti, settings=settings))
            ttl_rev = rclient.ttl(f"{TokenRevocationStore._KEY_PREFIX}{test_jti}")
            self.assertGreater(ttl_rev, 0)
            self.assertLessEqual(ttl_rev, 120)
            rclient.delete(f"{TokenRevocationStore._KEY_PREFIX}{test_jti}")
        finally:
            rclient.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
