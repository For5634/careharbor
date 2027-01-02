import asyncio
import json
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import router
from app.core.config import Settings
from app.core.database import Base, get_db
from app.core.enums import EmotionLabel, IntentType, RiskLevel, ToolJobKind, ToolJobStatus
from app.core.security import create_access_token
from app.core.time import utcnow
from app.models.entities import (
    AgentRunTrace,
    ChatSession,
    DeadLetterRecord,
    PsychologicalReport,
    ToolJob,
    UserAccount,
)
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient, close_sync_http_client, get_sync_http_client
from app.services.chat import ChatService
from app.services.privacy import PrivacySanitizer
from app.services.report import ReportService
from run_studio import configure_studio_env


class AuditHardeningTests(unittest.TestCase):
    def test_prod_alias_disables_demo_info_and_studio_quick_login(self):
        for env_name in ("prod", "PROD", "production"):
            settings = Settings(_env_file=None, app_environment=env_name, demo_quick_login=True)
            self.assertTrue(settings.is_production)
            app = FastAPI()
            app.include_router(router)
            with patch("app.api.routes.get_settings", return_value=settings), TestClient(app) as client:
                res = client.get("/api/demo/info")
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json(), {"enabled": False})

            with tempfile.TemporaryDirectory() as tmpdir:
                env = {"APP_ENVIRONMENT": env_name}
                summary = configure_studio_env(env, data_dir=Path(tmpdir))
                self.assertEqual(summary["demo_quick_login"], "false")

    def test_dlq_retry_refreshes_created_at_and_blocks_conflicts_with_409(self):
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        settings = Settings(_env_file=None, ai_provider="mock", knowledge_vector_enabled=False)

        app = FastAPI()
        app.include_router(router)

        def override_db():
            with factory() as db:
                yield db

        app.dependency_overrides[get_db] = override_db

        with factory() as db:
            admin = UserAccount(username="admin", display_name="Admin", password_hash="unused", roles_csv="ROLE_ADMIN")
            db.add(admin)
            db.flush()
            admin_headers = {"Authorization": f"Bearer {create_access_token(admin, settings)}"}

            session = ChatSession(public_id="s-dlq", user_id=admin.id, title="t")
            db.add(session)
            db.flush()
            report = PsychologicalReport(
                user_id=admin.id,
                session_id=session.id,
                content="test",
                intent=IntentType.RISK.value,
                emotion=EmotionLabel.HIGH_RISK.value,
                emotion_score=4.0,
                risk_level=RiskLevel.HIGH.value,
                confidence=0.95,
                summary="high",
            )
            db.add(report)
            db.flush()

            old_time = utcnow() - timedelta(minutes=30)
            dep_dead = ToolJob(
                report_id=report.id,
                kind=ToolJobKind.CASE_CREATE.value,
                status=ToolJobStatus.DEAD.value,
                attempts=3,
                max_attempts=3,
                created_at=old_time,
                run_after=old_time,
            )
            db.add(dep_dead)
            db.flush()

            alert_dead = ToolJob(
                report_id=report.id,
                kind=ToolJobKind.ALERT_SEND.value,
                status=ToolJobStatus.DEAD.value,
                attempts=3,
                max_attempts=3,
                depends_on_job_id=dep_dead.id,
                created_at=old_time,
                run_after=old_time,
            )
            db.add(alert_dead)
            db.flush()

            dlq_dep = DeadLetterRecord(job_id=dep_dead.id, report_id=report.id, kind=dep_dead.kind, reason="fail", payload="{}")
            dlq_alert = DeadLetterRecord(job_id=alert_dead.id, report_id=report.id, kind=alert_dead.kind, reason="fail", payload="{}")
            db.add_all([dlq_dep, dlq_alert])
            db.commit()
            dlq_dep_id, dlq_alert_id = dlq_dep.id, dlq_alert.id

        try:
            with (
                patch("app.api.routes.get_settings", return_value=settings),
                patch("app.core.security.get_settings", return_value=settings),
                TestClient(app) as client,
            ):
                # Retrying dependent ALERT_SEND while CASE_CREATE is still DEAD -> 409 Conflict
                blocked = client.post(f"/api/admin/dead-letters/{dlq_alert_id}/retry", headers=admin_headers)
                self.assertEqual(blocked.status_code, 409)

                # Retrying CASE_CREATE succeeds and refreshes created_at
                retried_dep = client.post(f"/api/admin/dead-letters/{dlq_dep_id}/retry", headers=admin_headers)
                self.assertEqual(retried_dep.status_code, 200)
                dep_payload = retried_dep.json()
                self.assertEqual(dep_payload["status"], ToolJobStatus.PENDING.value)
                self.assertGreater(dep_payload["createdAt"], old_time.isoformat())

                # Double-clicking retry while job is already PENDING -> 409 Conflict
                duplicate = client.post(f"/api/admin/dead-letters/{dlq_dep_id}/retry", headers=admin_headers)
                self.assertEqual(duplicate.status_code, 409)

                # Now that dependency is no longer DEAD, ALERT_SEND can be retried with fresh created_at
                retried_alert = client.post(f"/api/admin/dead-letters/{dlq_alert_id}/retry", headers=admin_headers)
                self.assertEqual(retried_alert.status_code, 200)
                self.assertGreater(retried_alert.json()["createdAt"], old_time.isoformat())
        finally:
            engine.dispose()

    def test_privacy_sanitizer_redacts_student_ids_without_corrupting_normal_numbers(self):
        sanitizer = PrivacySanitizer()
        text = "我的学号：2023010123，英文 Student ID: S2024-0088，2026 年复习 10 分钟，电话 13800138000"
        sanitized = sanitizer.sanitize(text)

        self.assertNotIn("2023010123", sanitized)
        self.assertNotIn("S2024-0088", sanitized)
        self.assertNotIn("13800138000", sanitized)
        self.assertIn("学号：[已脱敏]", sanitized)
        self.assertIn("Student ID: [已脱敏]", sanitized)
        self.assertIn("2026 年复习 10 分钟", sanitized)

    def test_report_service_avoids_n_plus_one_queries(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        try:
            for i in range(15):
                u = UserAccount(username=f"stu{i}", display_name=f"Stu {i}", password_hash="unused")
                db.add(u)
                db.flush()
                s = ChatSession(public_id=f"sid-{i}", user_id=u.id, title=f"t-{i}")
                db.add(s)
                db.flush()
                db.add(
                    PsychologicalReport(
                        user_id=u.id,
                        session_id=s.id,
                        content="c",
                        intent="CONSULT",
                        emotion="ANXIETY",
                        emotion_score=2.0,
                        risk_level="LOW",
                        confidence=0.8,
                        summary="s",
                    )
                )
                db.add(
                    AgentRunTrace(
                        user_id=u.id,
                        session_id=s.id,
                        intent="CONSULT",
                        risk_level="LOW",
                        original_input="orig",
                        sanitized_input="san",
                    )
                )
            db.commit()

            sql_count = {"n": 0}

            @event.listens_for(engine, "before_cursor_execute")
            def count_sql(*args):
                sql_count["n"] += 1

            service = ReportService(db)
            sql_count["n"] = 0
            reports = service.latest_reports()
            self.assertEqual(len(reports), 15)
            self.assertLessEqual(sql_count["n"], 3)

            sql_count["n"] = 0
            traces = service.agent_run_traces()
            self.assertEqual(len(traces), 15)
            self.assertLessEqual(sql_count["n"], 3)
        finally:
            db.close()
            engine.dispose()

    def test_chat_interrupt_only_runs_after_harness_completes_and_in_threadpool(self):
        main_tid = threading.get_ident()
        interrupt_tids = []

        class FailingRunHarness:
            def run(self, user, request):
                raise RuntimeError("boom during run")

            def interrupt(self):
                interrupt_tids.append(threading.get_ident())

        service = ChatService.__new__(ChatService)
        service.settings = Settings(_env_file=None, ai_provider="mock")
        service.agent_harness = FailingRunHarness()
        service.ai = None

        async def consume_err():
            return [c async for c in service.stream_chat(SimpleNamespace(username="s"), SimpleNamespace(sessionId=None, message="hi"))]

        asyncio.run(consume_err())
        self.assertEqual(interrupt_tids, [])

        class MidStreamDisconnectHarness:
            def run(self, user, request):
                return SimpleNamespace(
                    session=SimpleNamespace(public_id="s-disc"),
                    risk_level=RiskLevel.LOW.value,
                    knowledge_refused=False,
                    response_messages=[AiMessage(role="user", content="hi")],
                    report_id=None,
                    tool_plan=SimpleNamespace(report_id=None),
                    termination="ACCEPTED",
                )

            async def dispatch_tools(self, plan):
                return []

            def save_assistant_message(self, user, session, content):
                return None

            def interrupt(self):
                interrupt_tids.append(threading.get_ident())

        class TwoTokenAi:
            async def stream(self, messages):
                yield "first chunk "
                yield "second chunk"

        service.agent_harness = MidStreamDisconnectHarness()
        service.ai = TwoTokenAi()

        async def disconnect_early():
            stream = service.stream_chat(SimpleNamespace(username="s"), SimpleNamespace(sessionId=None, message="hi"))
            await anext(stream)
            await stream.aclose()

        asyncio.run(disconnect_early())
        self.assertEqual(len(interrupt_tids), 1)
        self.assertNotEqual(interrupt_tids[0], main_tid)

    def test_ai_client_pooling_and_stream_retry_before_first_token(self):
        close_sync_http_client()
        c1 = get_sync_http_client()
        c2 = get_sync_http_client()
        self.assertIs(c1, c2)
        close_sync_http_client()

        attempts = {"n": 0}

        class FakeResp:
            def __init__(self, status_code, lines):
                self.status_code = status_code
                self._lines = lines

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
                    raise httpx.HTTPStatusError("err", request=req, response=httpx.Response(self.status_code, request=req))

            async def aiter_lines(self):
                for line in self._lines:
                    yield line

        class FakeAsyncClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def stream(self, method, url, **kwargs):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise httpx.ConnectTimeout("timeout")
                if attempts["n"] == 2:
                    return FakeResp(503, [])
                return FakeResp(
                    200,
                    [
                        'data: {"choices": [{"delta": {"content": "stream-ok"}}]}',
                        "data: [DONE]",
                    ],
                )

        settings = Settings(
            _env_file=None,
            ai_provider="openai",
            openai_base_url="https://api.example.com/v1",
            openai_api_key="k",
            openai_model="gpt-4o-mini",
            ai_max_retries=2,
            ai_retry_backoff_seconds=0.0,
        )
        client = AiClient(settings, retry_backoff_seconds=0.0)

        async def collect():
            return [tok async for tok in client.stream([AiMessage(role="user", content="hi")])]

        with patch("app.services.ai.httpx.AsyncClient", FakeAsyncClient):
            tokens = asyncio.run(collect())

        self.assertEqual("".join(tokens), "stream-ok")
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(client.last_telemetry["attempts"], 3)

    def test_mcp_ensure_schema_initializes_once(self):
        import app.mcp_tools.server as mcp_server

        prev = mcp_server._SCHEMA_INITIALIZED
        mcp_server._SCHEMA_INITIALIZED = False
        try:
            with patch.object(mcp_server, "create_schema") as mock_create:
                mcp_server._ensure_schema()
                mcp_server._ensure_schema()
                self.assertEqual(mock_create.call_count, 1)
        finally:
            mcp_server._SCHEMA_INITIALIZED = prev

    def test_frontend_hardening_markers(self):
        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        admin_js = (static_dir / "admin.js").read_text(encoding="utf-8")
        student_js = (static_dir / "student.js").read_text(encoding="utf-8")
        student_html = (static_dir / "student.html").read_text(encoding="utf-8")
        admin_html = (static_dir / "admin.html").read_text(encoding="utf-8")

        self.assertIn("response.status === 401", admin_js)
        self.assertIn("AUTO_LOAD_CASE_NOTES_LIMIT", admin_js)
        self.assertIn("createRequestId", student_js)
        self.assertIn("renderAssistantMarkdown", student_js)
        self.assertIn("?v=careharbor-v3", student_html)
        self.assertNotIn("?v=role-split-20260617", student_html)
        self.assertIn('id="passwordDialog"', student_html)
        self.assertIn('id="reportRiskFilters"', admin_html)
        self.assertIn('id="traceRiskFilters"', admin_html)
        self.assertIn('id="caseStatusFilters"', admin_html)
        self.assertIn('data-tab="ops"', admin_html)


if __name__ == "__main__":
    unittest.main()
