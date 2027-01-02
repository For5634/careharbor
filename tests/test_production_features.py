from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import router
from app.core.config import Settings
from app.core.database import Base, get_db
from app.core.observability import METRICS, sanitize_request_id
from app.core.security import (
    client_ip_from_request,
    create_access_token,
    hash_password,
    reset_auth_rate_limiter,
    reset_token_revocations,
)
from app.main import KnowledgeBodyLimit, RequestIdAndMetricsMiddleware, SecurityAndCacheHeadersMiddleware
from app.models.entities import ChatMessage, ChatSession, UserAccount
from app.services.chat import student_tokens
from app.services.memory import RedisShortTermMemoryStore


def _build_test_app(settings: Settings):
    app = FastAPI()
    app.add_middleware(KnowledgeBodyLimit)
    app.add_middleware(SecurityAndCacheHeadersMiddleware)
    app.add_middleware(RequestIdAndMetricsMiddleware)
    app.include_router(router)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)

    def override():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override
    return app, engine, factory


class ProductionFeaturesTests(unittest.TestCase):
    def setUp(self):
        reset_auth_rate_limiter()
        reset_token_revocations()
        METRICS.reset()

    def tearDown(self):
        reset_auth_rate_limiter()
        reset_token_revocations()

    def test_trusted_proxy_ip_extraction_ignores_untrusted_spoofing(self):
        def _fake_request(peer_host: str, headers: dict[str, str]):
            return SimpleNamespace(
                client=SimpleNamespace(host=peer_host),
                headers={k.lower(): v for k, v in headers.items()},
            )

        # Default (empty TRUSTED_PROXY_IPS): spoofed X-Forwarded-For MUST be ignored
        no_proxy = Settings(_env_file=None, trusted_proxy_ips="")
        req_spoof = _fake_request("198.51.100.10", {"x-forwarded-for": "203.0.113.99"})
        self.assertEqual(client_ip_from_request(req_spoof, no_proxy), "198.51.100.10")

        # Direct untrusted peer even when TRUSTED_PROXY_IPS is set -> still ignored
        with_proxy = Settings(_env_file=None, trusted_proxy_ips="127.0.0.1,10.0.0.0/8")
        self.assertEqual(client_ip_from_request(req_spoof, with_proxy), "198.51.100.10")

        # Trusted proxy peer -> walk XFF right-to-left skipping trusted proxies
        req_chain = _fake_request("127.0.0.1", {"x-forwarded-for": "1.1.1.1, 203.0.113.42, 10.20.30.40"})
        self.assertEqual(client_ip_from_request(req_chain, with_proxy), "203.0.113.42")

        # Fallback to X-Real-IP when XFF is absent
        req_real = _fake_request("10.0.0.5", {"x-real-ip": "198.51.100.77"})
        self.assertEqual(client_ip_from_request(req_real, with_proxy), "198.51.100.77")

    def test_health_readiness_request_id_and_admin_metrics(self):
        settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
        )
        app, engine, factory = _build_test_app(settings)
        with factory() as db:
            admin = UserAccount(username="adm", display_name="Admin", password_hash=hash_password("AdminPass123!"), roles_csv="ROLE_ADMIN,ROLE_USER")
            stu = UserAccount(username="stu", display_name="Student", password_hash=hash_password("StudentPass123!"), roles_csv="ROLE_USER")
            db.add_all([admin, stu])
            db.commit()
            admin_headers = {"Authorization": "Bearer " + create_access_token(admin, settings)}
            stu_headers = {"Authorization": "Bearer " + create_access_token(stu, settings)}

        with (
            patch("app.api.routes.get_settings", return_value=settings),
            patch("app.core.security.get_settings", return_value=settings),
            patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
            TestClient(app) as client,
        ):
            # Healthy readiness probe + X-Request-ID echo & invalid ID regeneration
            ok = client.get("/actuator/health", headers={"X-Request-ID": "trace-abc-123"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["status"], "UP")
            self.assertEqual(ok.json()["checks"]["database"], "UP")
            self.assertEqual(ok.headers.get("x-request-id"), "trace-abc-123")

            bad_id = client.get("/config", headers={"X-Request-ID": "bad\r\ninjection"})
            self.assertEqual(bad_id.status_code, 200)
            self.assertNotIn("bad", bad_id.headers.get("x-request-id", ""))
            self.assertTrue(len(bad_id.headers.get("x-request-id", "")) >= 8)
            self.assertEqual(sanitize_request_id("valid_id-1.0"), "valid_id-1.0")

            # Prometheus & JSON metrics require admin role
            self.assertEqual(client.get("/api/admin/metrics", headers=stu_headers).status_code, 403)
            prom = client.get("/api/admin/metrics", headers=admin_headers)
            self.assertEqual(prom.status_code, 200)
            self.assertIn("careharbor_http_requests_total", prom.text)
            self.assertIn("careharbor_tool_queue_pending", prom.text)

            js_metrics = client.get("/api/admin/metrics?format=json", headers=admin_headers)
            self.assertEqual(js_metrics.status_code, 200)
            self.assertIn("gauges", js_metrics.json())
            self.assertIn("httpRequests", js_metrics.json())

            # Simulated DB failure -> readiness probe returns 503 DOWN
            class _BrokenDb:
                def execute(self, *args, **kwargs):
                    raise RuntimeError("db unavailable")

            app.dependency_overrides[get_db] = lambda: (yield _BrokenDb())
            down = client.get("/actuator/health")
            self.assertEqual(down.status_code, 503)
            self.assertEqual(down.json()["status"], "DOWN")
            self.assertEqual(down.json()["checks"]["database"], "DOWN")
        engine.dispose()

    def test_logout_revocation_password_change_and_admin_users(self):
        settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
        )
        app, engine, factory = _build_test_app(settings)
        with factory() as db:
            admin = UserAccount(username="adm", display_name="Admin", password_hash=hash_password("AdminPass123!"), roles_csv="ROLE_ADMIN,ROLE_USER")
            stu = UserAccount(username="stu", display_name="Student", password_hash=hash_password("StudentPass123!"), roles_csv="ROLE_USER")
            db.add_all([admin, stu])
            db.commit()
            admin_token = create_access_token(admin, settings)
            stu_token = create_access_token(stu, settings)

        with (
            patch("app.api.routes.get_settings", return_value=settings),
            patch("app.core.security.get_settings", return_value=settings),
            patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
            TestClient(app) as client,
        ):
            # 1. Logout immediately revokes Bearer token
            stu_headers = {"Authorization": f"Bearer {stu_token}"}
            self.assertEqual(client.get("/api/profile", headers=stu_headers).status_code, 200)
            out = client.post("/api/auth/logout", headers=stu_headers)
            self.assertEqual(out.status_code, 200)
            self.assertTrue(out.json()["revoked"])
            self.assertEqual(client.get("/api/profile", headers=stu_headers).status_code, 401)

            # 2. Password change requires valid current password, invalidates old token, returns fresh token
            login_resp = client.post("/api/auth/login", json={"username": "stu", "password": "StudentPass123!"})
            self.assertEqual(login_resp.status_code, 200)
            fresh_token = login_resp.json()["accessToken"]
            fresh_headers = {"Authorization": f"Bearer {fresh_token}"}

            wrong_pw = client.post(
                "/api/auth/change-password",
                headers=fresh_headers,
                json={"currentPassword": "WrongPassword", "newPassword": "NewStrongPassword456!"},
            )
            self.assertEqual(wrong_pw.status_code, 400)

            changed = client.post(
                "/api/auth/change-password",
                headers=fresh_headers,
                json={"currentPassword": "StudentPass123!", "newPassword": "NewStrongPassword456!"},
            )
            self.assertEqual(changed.status_code, 200)
            new_token = changed.json()["accessToken"]
            self.assertEqual(client.get("/api/profile", headers=fresh_headers).status_code, 401)
            self.assertEqual(client.get("/api/profile", headers={"Authorization": f"Bearer {new_token}"}).status_code, 200)

            # 3. Admin users list & create with duplicate conflict and student 403 guard
            admin_headers = {"Authorization": f"Bearer {admin_token}"}
            self.assertEqual(client.get("/api/admin/users", headers={"Authorization": f"Bearer {new_token}"}).status_code, 403)
            created = client.post(
                "/api/admin/users",
                headers=admin_headers,
                json={"username": "counselor_li", "displayName": "李老师", "password": "CounselorPass123!", "role": "admin"},
            )
            self.assertEqual(created.status_code, 201)
            self.assertIn("ROLE_ADMIN", created.json()["roles"])

            dup = client.post(
                "/api/admin/users",
                headers=admin_headers,
                json={"username": "counselor_li", "displayName": "李老师", "password": "CounselorPass123!", "role": "admin"},
            )
            self.assertEqual(dup.status_code, 409)

            listed = client.get("/api/admin/users", headers=admin_headers)
            self.assertEqual(listed.status_code, 200)
            self.assertIn("counselor_li", [u["username"] for u in listed.json()])

            # TOCTOU-free missing case ack & note return 404 cleanly
            self.assertEqual(client.post("/api/admin/cases/999999/ack", headers=admin_headers, json={"note": ""}).status_code, 404)
            self.assertEqual(client.post("/api/admin/cases/999999/notes", headers=admin_headers, json={"note": "hi"}).status_code, 404)
        engine.dispose()

    def test_student_sessions_isolation_and_extended_stream_guard(self):
        settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
        )
        app, engine, factory = _build_test_app(settings)
        with factory() as db:
            admin = UserAccount(username="adm", display_name="Admin", password_hash="x", roles_csv="ROLE_ADMIN,ROLE_USER")
            s1 = UserAccount(username="s1", display_name="S1", password_hash="x", roles_csv="ROLE_USER")
            s2 = UserAccount(username="s2", display_name="S2", password_hash="x", roles_csv="ROLE_USER")
            db.add_all([admin, s1, s2])
            db.flush()
            sess1 = ChatSession(user_id=s1.id, public_id="pub-s1", title="我的焦虑")
            sess2 = ChatSession(user_id=s2.id, public_id="pub-s2", title="室友关系")
            db.add_all([sess1, sess2])
            db.flush()
            db.add_all(
                [
                    ChatMessage(user_id=s1.id, session_id=sess1.id, role="USER", content="最近失眠"),
                    ChatMessage(user_id=s1.id, session_id=sess1.id, role="ASSISTANT", content="我在听你说。"),
                    ChatMessage(user_id=s2.id, session_id=sess2.id, role="USER", content="私密内容"),
                ]
            )
            db.commit()
            h_admin = {"Authorization": "Bearer " + create_access_token(admin, settings)}
            h_s1 = {"Authorization": "Bearer " + create_access_token(s1, settings)}

        with (
            patch("app.api.routes.get_settings", return_value=settings),
            patch("app.core.security.get_settings", return_value=settings),
            patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/api/sessions/me", headers=h_admin).status_code, 403)
            mine = client.get("/api/sessions/me", headers=h_s1)
            self.assertEqual(mine.status_code, 200)
            items = mine.json()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["sessionId"], "pub-s1")
            self.assertEqual(items[0]["messageCount"], 2)
            self.assertEqual(set(items[0].keys()), {"sessionId", "title", "messageCount", "createdAt", "updatedAt"})

            detail = client.get("/api/sessions/me/pub-s1", headers=h_s1)
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(len(detail.json()["messages"]), 2)

            # Cross-student session isolation -> 404
            self.assertEqual(client.get("/api/sessions/me/pub-s2", headers=h_s1).status_code, 404)
        engine.dispose()

        # Extended student_tokens guard catches split internal tags
        async def _fake_stream():
            for chunk in ("你好，" + "这里是一些很长的正常陪伴文本" * 5, "SAFETY_OVER", "RIDE triggered"):
                yield chunk

        async def _collect():
            return "".join([t async for t in student_tokens(_fake_stream())])

        guarded = asyncio.run(_collect())
        self.assertNotIn("SAFETY_OVERRIDE", guarded)
        self.assertIn("\n\n我可以继续和你讨论目前遇到的问题。", guarded)

    def test_deterministic_agent_models_parsers_task_reopen_and_decide_guard(self):
        from app.agents.events import AgentTask, CollaborationBlackboard, TaskStatus
        from app.agents.registry import AgentCapability, AgentDecision, AgentProfile, AgentRegistry
        from app.core.enums import IntentType
        from app.services.agent_models import AgentModelRegistry
        from app.services.ai import _compute_retry_delay, parse_intent_label
        from app.services.assessment import _parse_assessment_json

        # 1. Deterministic agent aliases default to 0.0 while ResponseAgent uses 0.35; explicit Settings override works
        default_settings = Settings(_env_file=None, ai_provider="openai", openai_model="deepseek-chat")
        reg = AgentModelRegistry(default_settings)
        self.assertEqual(reg.profile_for("UnderstandingAgent").temperature, 0.0)
        self.assertEqual(reg.profile_for("SafetyAgent").temperature, 0.0)
        self.assertEqual(reg.profile_for("ContextAgent").temperature, 0.0)
        self.assertEqual(reg.profile_for("ResponseAgent").temperature, 0.35)

        override_settings = Settings(
            _env_file=None,
            ai_provider="openai",
            agent_model_understanding_temperature=0.15,
            agent_model_understanding_max_tokens=32,
        )
        reg_override = AgentModelRegistry(override_settings)
        self.assertEqual(reg_override.profile_for("UnderstandingAgent").temperature, 0.15)
        self.assertEqual(reg_override.profile_for("UnderstandingAgent").max_tokens, 32)

        # 2. Word-boundary intent parser & raw_decode JSON assessment parser
        self.assertEqual(parse_intent_label("Intent: CONSULT."), IntentType.CONSULT)
        self.assertEqual(parse_intent_label("  risk  "), IntentType.RISK)
        self.assertIsNone(parse_intent_label("unchatted"))

        parsed = _parse_assessment_json(
            'Result:\n{"emotion":"ANXIETY","emotionScore":2.1,"risk":"LOW","confidence":0.8,"summary":"stress"}\nExtra note: {not json}'
        )
        self.assertEqual(parsed["emotion"], "ANXIETY")
        self.assertEqual(parsed["risk"], "LOW")

        # 3. Retry-After header honoring & jitter bounds
        self.assertEqual(_compute_retry_delay(0.5, 0, "2.5", jitter=True), 2.5)
        self.assertEqual(_compute_retry_delay(0.5, 0, "99", jitter=True), 10.0)
        jittered = _compute_retry_delay(1.0, 0, None, jitter=True)
        self.assertTrue(0.85 <= jittered <= 1.15)

        # 4. AgentTask.claim() after reopen() restores CLAIMED status even when agent was already in claimed_by
        task = AgentTask(
            id="t1",
            title="understand",
            required_capabilities=frozenset({AgentCapability.UNDERSTANDING.value}),
        )
        claimed = task.claim("UnderstandingAgent")
        self.assertEqual(claimed.status, TaskStatus.CLAIMED)
        reopened = claimed.reopen()
        self.assertEqual(reopened.status, TaskStatus.OPEN)
        reclaimed = reopened.claim("UnderstandingAgent")
        self.assertEqual(reclaimed.status, TaskStatus.CLAIMED)

        # 5. AgentRegistry.candidate_decisions_for() catches misbehaving decide() without crashing
        class _BrokenAgent:
            profile = AgentProfile(name="BrokenAgent", capabilities=frozenset({AgentCapability.UNDERSTANDING}))

            def decide(self, task, board):
                raise RuntimeError("boom in decide")

            def act(self, task, board):
                raise NotImplementedError

        class _HealthyAgent:
            profile = AgentProfile(name="HealthyAgent", capabilities=frozenset({AgentCapability.UNDERSTANDING}))

            def decide(self, task, board):
                return AgentDecision(claim=True, confidence=0.95, reason="ready")

            def act(self, task, board):
                raise NotImplementedError

        registry = AgentRegistry([_BrokenAgent(), _HealthyAgent()])
        board = CollaborationBlackboard(
            turn_id="turn-1",
            user_id=1,
            session_id="s1",
            user_input="hi",
            model_input="hi",
        )
        eligible = registry.candidate_decisions_for(reopened, board)
        self.assertEqual([c.agent.profile.name for c in eligible], ["HealthyAgent"])

    def test_ai_client_json_mode_fallback_malformed_sse_and_telemetry_propagation(self):
        import json as _json
        import httpx
        from app.models.entities import AgentRunTrace
        from app.schemas.dtos import AiMessage
        from app.services.agent_models import LlmTelemetryCollector
        from app.services.ai import AiClient

        settings = Settings(
            _env_file=None,
            ai_provider="openai",
            openai_api_key="sk-test",
            openai_base_url="https://api.example.test/v1",
            openai_model="test-model",
            ai_max_retries=0,
        )
        collector = LlmTelemetryCollector()
        client = AiClient(settings, retry_backoff_seconds=0.0, agent_name="SafetyAgent", telemetry_sink=collector.record)

        # 1. response_format 400 gracefully retries once without response_format
        seen_payloads: list[dict] = []

        def _fake_post(url, headers=None, json=None, timeout=None):
            seen_payloads.append(dict(json))
            req = httpx.Request("POST", url)
            if len(seen_payloads) == 1:
                return httpx.Response(400, json={"error": "response_format unsupported"}, request=req)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"emotion":"NORMAL","emotionScore":0,"risk":"LOW","confidence":0.9,"summary":"ok"}'}}],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30},
                },
                request=req,
            )

        with patch("app.services.ai.httpx.post", side_effect=_fake_post):
            out = client.complete([AiMessage(role="user", content="hello")], temperature=0.0, json_mode=True)
        self.assertIn('"emotion":"NORMAL"', out)
        self.assertIn("response_format", seen_payloads[0])
        self.assertNotIn("response_format", seen_payloads[1])
        self.assertEqual(seen_payloads[1]["temperature"], 0.0)
        snaps = collector.snapshot()
        self.assertEqual(len(snaps), 1)
        self.assertEqual(snaps[0]["usage"]["total_tokens"], 30)
        self.assertFalse(snaps[0]["usage"]["estimated"])

        # 2. Streaming: stream_options 400 fallback + malformed SSE frame skipped cleanly
        stream_payloads: list[dict] = []

        class _FakeStreamResp:
            def __init__(self, status_code: int, lines: list[str]):
                self.status_code = status_code
                self._lines = lines
                self.headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
                    raise httpx.HTTPStatusError("bad request", request=req, response=httpx.Response(self.status_code, request=req))

            async def aiter_lines(self):
                for line in self._lines:
                    yield line

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, headers=None, json=None):
                stream_payloads.append(dict(json))
                if len(stream_payloads) == 1:
                    return _FakeStreamResp(400, [])
                return _FakeStreamResp(
                    200,
                    [
                        "data: {broken json frame",
                        'data: {"choices":[{"delta":{"content":"你好"}}]}',
                        'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}',
                        "data: [DONE]",
                    ],
                )

        async def _collect_stream():
            return "".join([chunk async for chunk in client.stream([AiMessage(role="user", content="hi")])])

        with patch("app.services.ai.httpx.AsyncClient", _FakeAsyncClient):
            streamed = asyncio.run(_collect_stream())

        self.assertEqual(streamed, "你好")
        self.assertIn("stream_options", stream_payloads[0])
        self.assertNotIn("stream_options", stream_payloads[1])
        self.assertEqual(client.last_telemetry["usage"]["total_tokens"], 25)

        # 3. End-to-end mock chat stream persists llm_telemetry + stream_telemetry into trace & metrics
        mock_settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
        )
        app, engine, factory = _build_test_app(mock_settings)
        with factory() as db:
            admin = UserAccount(username="adm", display_name="Admin", password_hash="x", roles_csv="ROLE_ADMIN,ROLE_USER")
            stu = UserAccount(username="stu", display_name="Student", password_hash="x", roles_csv="ROLE_USER")
            db.add_all([admin, stu])
            db.commit()
            h_admin = {"Authorization": "Bearer " + create_access_token(admin, mock_settings)}
            h_stu = {"Authorization": "Bearer " + create_access_token(stu, mock_settings)}

        with (
            patch("app.api.routes.get_settings", return_value=mock_settings),
            patch("app.core.security.get_settings", return_value=mock_settings),
            patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
            TestClient(app) as tc,
        ):
            res = tc.post("/api/chat/stream", headers=h_stu, json={"message": "最近考试压力很大睡不着"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("event: done", res.text)

            traces_resp = tc.get("/api/admin/agent-traces", headers=h_admin)
            self.assertEqual(traces_resp.status_code, 200)
            steps = traces_resp.json()[0]["agentSteps"]
            kinds = {entry.get("kind") for entry in steps if isinstance(entry, dict)}
            self.assertIn("llm_telemetry", kinds)
            self.assertIn("stream_telemetry", kinds)
            stream_entry = next(e for e in steps if isinstance(e, dict) and e.get("kind") == "stream_telemetry")
            self.assertIn("harnessMs", stream_entry)
            self.assertIn("ttftMs", stream_entry)
            self.assertIn("totalMs", stream_entry)

            prom = tc.get("/api/admin/metrics", headers=h_admin).text
            self.assertIn("careharbor_llm_calls_total", prom)
            self.assertIn("careharbor_llm_tokens_total", prom)
            js_m = tc.get("/api/admin/metrics?format=json", headers=h_admin).json()
            self.assertTrue(js_m["llmCalls"])
            self.assertTrue(js_m["llmTokens"])

        engine.dispose()


if __name__ == "__main__":
    unittest.main()

