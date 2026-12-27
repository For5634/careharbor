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


if __name__ == "__main__":
    unittest.main()
