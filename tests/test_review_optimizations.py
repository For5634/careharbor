from __future__ import annotations

import asyncio
from collections import defaultdict
import importlib.util
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool, StaticPool

import run_studio
from app.agents.coordinator import EventDrivenCoordinator
from app.agents.events import (
    AgentArtifact,
    AgentEventType,
    AgentTask,
    AgentTurnResult,
    CollaborationBlackboard,
    TaskStatus,
)
from app.agents.langgraph_runtime import LangGraphAgentRuntimeService
from app.agents.registry import AgentCapability, AgentDecision, AgentProfile, AgentRegistry
from app.api.routes import router
from app.core.bootstrap import _validate_bootstrap_credentials, _validate_production_accounts, seed_data
from app.core.config import Settings
from app.core.database import Base, get_db
from app.core.enums import EmotionLabel, IntentType, RiskCaseStatus, RiskLevel, ToolJobKind, ToolJobStatus
from app.core.security import (
    authenticate_credentials,
    create_access_token,
    hash_password,
    reset_auth_rate_limiter,
)
from app.main import KnowledgeBodyLimit, SecurityAndCacheHeadersMiddleware, create_app
from app.mcp_tools import server as mcp_server
from app.models.entities import (
    ChatMessage,
    ChatSession,
    KnowledgeChunk,
    PsychologicalReport,
    RiskCase,
    ToolAuditRecord,
    ToolJob,
    UserAccount,
)
from app.schemas.dtos import (
    AgentRunTraceResponse,
    ChatRequest,
    ConversationMessageResponse,
    ReportResponse,
    RiskCaseResponse,
)
from app.services.agent_models import AgentModelRegistry
from app.services.ai import AiClient, AiMessage, has_high_risk_signal
from app.services.assessment import _parse_assessment_json, heuristic
from app.services.chat import managed_chat_stream
from app.services.knowledge import KnowledgeService, clear_knowledge_runtime_cache
from app.services.mcp_client import _build_mcp_subprocess_env
from app.services.memory import RedisShortTermMemoryStore, close_redis_memory_clients
from app.services.privacy import PrivacySanitizer
from app.services.retrieval_confidence import has_exact_fact_evidence
from app.services.skills import CareHarborSkillLibrary, _split_frontmatter
from app.services.tool_queue import ToolQueueWorker
from app.services.tools import ToolOrchestrationService, sanitize_excel_cell
from app.services.trace import _compact_artifact_payload
from app.services.vector_store import VectorStoreUnavailable, clear_vector_store_cache


class SafetyPrivacyAssessmentOptimizationTests(unittest.TestCase):
    def test_high_risk_academic_comma_and_high_lethality_signals(self):
        positives = [
            "写论文写到崩溃，想自杀，不想活了",
            "写完这篇论文就自杀",
            "这门课程挂了，真的不想活了，想自杀",
            "My research failed, I'm going to kill myself",
            "我吞了一整瓶安眠药，好想死",
            "今晚准备跳楼或者割腕",
            "活不下去了，想去死",
            "我已经和亲友道别，明天不会再出现了",
        ]
        for text in positives:
            with self.subTest(positive=text):
                self.assertTrue(has_high_risk_signal(text), f"Expected HIGH signal for: {text}")

        negatives = [
            "我不想死",
            "小说人物说不想活，解释一下修辞",
            "我在写一篇关于青少年自杀预防的课程论文，怎么查公开统计口径？",
            "我想翻译一篇自杀预防的论文",
        ]
        for text in negatives:
            with self.subTest(negative=text):
                self.assertFalse(has_high_risk_signal(text), f"Expected False for: {text}")

    def test_privacy_sanitizer_boundaries(self):
        sanitizer = PrivacySanitizer()
        self.assertEqual(
            sanitizer.sanitize("我的身份证是11010119900307123X请保密"),
            "我的身份证是[已脱敏]请保密",
        )
        self.assertEqual(
            sanitizer.sanitize("老人证号110101193801021234记录"),
            "老人证号[已脱敏]记录",
        )
        self.assertEqual(
            sanitizer.sanitize("电话138-1234-5678和139 8765 4321"),
            "电话[已脱敏]和[已脱敏]",
        )
        self.assertEqual(
            sanitizer.sanitize("联系邮箱test.user@campus.edu.cn谢谢老师"),
            "联系邮箱[已脱敏]谢谢老师",
        )
        self.assertEqual(
            sanitizer.sanitize("我的学号是2023010203，同学学号=2023010204"),
            "我的学号是[已脱敏]，同学学号=[已脱敏]",
        )

    def test_assessment_parser_fences_and_heuristic_high_risk(self):
        payload = '{"intent":"CONSULT","emotion":"ANXIOUS","emotionScore":2,"risk":"MEDIUM","confidence":0.88,"summary":"焦虑"}'
        for raw in (
            f"```\n{payload}\n```",
            f"```JSON\n{payload}\n```",
            f"以下是评估结果：\n{payload}\n请查收。",
        ):
            parsed = _parse_assessment_json(raw)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["risk"], "MEDIUM")

        assessed = heuristic("今晚准备跳楼，真的活不下去了")
        self.assertEqual(assessed.risk, RiskLevel.HIGH)
        self.assertEqual(assessed.emotion, EmotionLabel.HIGH_RISK)


class StreamRedisAiOptimizationTests(unittest.TestCase):
    def tearDown(self):
        close_redis_memory_clients()

    def test_managed_chat_stream_releases_db_connections_without_pool_leak(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "stream_pool.sqlite3"
            engine = create_engine(
                f"sqlite:///{db_path}",
                connect_args={"check_same_thread": False},
                poolclass=QueuePool,
                pool_size=2,
                max_overflow=0,
                pool_timeout=1.0,
            )
            Base.metadata.create_all(engine)
            with Session(engine) as db:
                user = UserAccount(
                    username="pool_student",
                    password_hash="unused",
                    display_name="Pool Student",
                    roles_csv="ROLE_USER",
                )
                db.add(user)
                db.commit()
                user_id = user.id

            settings = Settings(
                _env_file=None,
                ai_provider="mock",
                agent_framework="custom",
                knowledge_vector_enabled=False,
                tool_queue_enabled=True,
            )

            async def _run():
                with patch.object(RedisShortTermMemoryStore, "_connect", return_value=None):
                    for idx in range(10):
                        req = ChatRequest(
                            sessionId="missing-session" if idx % 2 == 0 else None,
                            message="你好，今天天气不错",
                            requestId=f"pool-req-{idx}",
                        )
                        chunks = [
                            chunk
                            async for chunk in managed_chat_stream(engine, user_id, req, settings)
                        ]
                        self.assertTrue(chunks)
                        if idx % 2 == 0:
                            self.assertTrue(any("event: error" in c for c in chunks))
                        else:
                            self.assertTrue(any('"type": "done"' in c for c in chunks))

            asyncio.run(_run())
            engine.dispose()

    def test_redis_failure_cooldown_prevents_per_turn_reconnect_storms(self):
        close_redis_memory_clients()
        settings = Settings(_env_file=None, redis_url="redis://127.0.0.1:1/15")
        attempts = 0

        class _BoomRedis:
            class Redis:
                @staticmethod
                def from_url(*args, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    raise OSError("connection refused")

        with patch("app.services.memory.import_module", return_value=_BoomRedis):
            store1 = RedisShortTermMemoryStore(settings)
            store2 = RedisShortTermMemoryStore(settings)
            self.assertEqual(store1.load_recent("s-1"), [])
            self.assertEqual(store2.load_recent("s-1"), [])
            self.assertEqual(attempts, 1)

    def test_ollama_stream_retry_and_error_payload_and_openai_nospace_sse(self):
        class _FakeStreamResp:
            def __init__(self, status_code: int, lines: list[str]):
                self.status_code = status_code
                self._lines = lines

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    req = httpx.Request("POST", "http://localhost:11434/api/chat")
                    resp = httpx.Response(self.status_code, request=req)
                    raise httpx.HTTPStatusError("upstream error", request=req, response=resp)

            async def aiter_lines(self):
                for line in self._lines:
                    yield line

        calls = {"n": 0}

        class _RetryAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def stream(self, method, url, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    return _FakeStreamResp(503, [])
                return _FakeStreamResp(
                    200,
                    [
                        json.dumps({"message": {"content": "你好"}}),
                        json.dumps({"done": True}),
                    ],
                )

        ollama_settings = Settings(
            _env_file=None,
            ai_provider="ollama",
            ai_max_retries=2,
            ai_retry_backoff_seconds=0.0,
        )
        client = AiClient(ollama_settings)

        async def _collect_retry():
            with patch("app.services.ai.httpx.AsyncClient", _RetryAsyncClient):
                return [tok async for tok in client.stream([AiMessage(role="user", content="你好")])]

        tokens = asyncio.run(_collect_retry())
        self.assertEqual("".join(tokens), "你好")
        self.assertEqual(calls["n"], 2)

        class _ErrorPayloadClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def stream(self, method, url, **kwargs):
                return _FakeStreamResp(200, [json.dumps({"error": "model not found"})])

        ollama_no_retry = Settings(
            _env_file=None,
            ai_provider="ollama",
            ai_max_retries=0,
            ai_retry_backoff_seconds=0.0,
        )
        client_err = AiClient(ollama_no_retry)

        async def _collect_err():
            with patch("app.services.ai.httpx.AsyncClient", _ErrorPayloadClient):
                return [tok async for tok in client_err.stream([AiMessage(role="user", content="你好")])]

        with self.assertRaises(RuntimeError) as err_ctx:
            asyncio.run(_collect_err())
        self.assertIn("model not found", str(err_ctx.exception))

        class _OpenAiClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def stream(self, method, url, **kwargs):
                return _FakeStreamResp(
                    200,
                    [
                        'data:{"choices":[{"delta":{"content":"欢迎"}}]}',
                        'data:{"choices":[{"delta":{"content":"回来"}}]}',
                        "data:[DONE]",
                    ],
                )

        openai_settings = Settings(
            _env_file=None,
            ai_provider="openai",
            openai_api_key="sk-test",
            ai_max_retries=0,
        )
        openai_client = AiClient(openai_settings)

        async def _collect_openai():
            with patch("app.services.ai.httpx.AsyncClient", _OpenAiClient):
                return [tok async for tok in openai_client.stream([AiMessage(role="user", content="你好")])]

        self.assertEqual("".join(asyncio.run(_collect_openai())), "欢迎回来")

    def test_agent_model_registry_normalizes_provider_case(self):
        settings = Settings(
            _env_file=None,
            ai_provider=" OpenAI ",
            openai_api_key="sk-test",
            agent_model_response_provider=" OLLAMA ",
            agent_model_response_model="qwen2.5",
        )
        registry = AgentModelRegistry(settings)
        resp_client = registry.client_for("ResponseAgent")
        other_client = registry.client_for("IntentAgent")
        self.assertEqual(resp_client.settings.ai_provider, "ollama")
        self.assertEqual(resp_client.settings.ollama_model, "qwen2.5")
        self.assertEqual(other_client.settings.ai_provider, "openai")


class AgentRagOptimizationTests(unittest.TestCase):
    def tearDown(self):
        clear_knowledge_runtime_cache()
        clear_vector_store_cache()

    def test_parallel_worker_exception_isolation_preserves_safety_high_risk(self):
        class _SafeWorker:
            parallel_safe = True
            profile = AgentProfile(name="SafetyAgent", capabilities=frozenset({AgentCapability.SAFETY}))

            def decide(self, task, board):
                return AgentDecision(claim=task.id == "t-safety", confidence=0.95, reason="risk")

            def act(self, task, board):
                return AgentTurnResult(
                    artifacts=(
                        AgentArtifact(
                            id="art-risk",
                            owner="SafetyAgent",
                            kind="risk_assessment",
                            payload={"risk": RiskLevel.HIGH.value, "emotion": "HIGH_RISK", "intent": "RISK"},
                            task_id=task.id,
                        ),
                    ),
                )

        class _ExplodingWorker:
            parallel_safe = True
            profile = AgentProfile(name="IntentAgent", capabilities=frozenset({AgentCapability.UNDERSTANDING}))

            def decide(self, task, board):
                return AgentDecision(claim=task.id == "t-intent", confidence=0.9, reason="intent")

            def act(self, task, board):
                raise RuntimeError("transient model failure")

        class _DbClaimingWorker:
            parallel_safe = True
            profile = AgentProfile(
                name="DbReaderAgent",
                capabilities=frozenset({AgentCapability.UNDERSTANDING}),
                tool_permissions=frozenset({"db.read"}),
            )

        class _StubCoordinatorAgent:
            name = "CoordinatorAgent"

        settings = Settings(
            _env_file=None,
            agent_parallel_claims_enabled=True,
            agent_parallel_worker_timeout_seconds=5.0,
            agent_max_rounds=1,
        )
        registry = AgentRegistry([_SafeWorker(), _ExplodingWorker()])
        coordinator = EventDrivenCoordinator(registry, _StubCoordinatorAgent(), settings)

        # Verify _is_parallel_safe rejects DB-accessing worker and serial task kinds even if parallel_safe=True
        self.assertFalse(
            coordinator._is_parallel_safe(AgentTask(id="t1", title="x", metadata={"kind": "intent"}), _DbClaimingWorker())
        )
        self.assertFalse(
            coordinator._is_parallel_safe(AgentTask(id="t2", title="x", metadata={"kind": "context"}), _SafeWorker())
        )

        board = CollaborationBlackboard(
            turn_id="turn-iso",
            user_input="我不想活了",
            model_input="我不想活了",
            tasks={
                "t-safety": AgentTask(
                    id="t-safety",
                    title="Risk",
                    required_capabilities=frozenset({AgentCapability.SAFETY.value}),
                    metadata={"kind": "risk"},
                ),
                "t-intent": AgentTask(
                    id="t-intent",
                    title="Intent",
                    required_capabilities=frozenset({AgentCapability.UNDERSTANDING.value}),
                    metadata={"kind": "intent"},
                ),
            },
        )
        claim_counts: dict[str, int] = defaultdict(int)
        candidates = coordinator._claim_candidates(board, claim_counts)
        groups = coordinator._partition_candidates(candidates)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)
        updated = coordinator._execute_parallel_group(board, groups[0], claim_counts)
        self.assertEqual(updated.tasks["t-safety"].status, TaskStatus.CLOSED)
        self.assertEqual(updated.tasks["t-intent"].status, TaskStatus.OPEN)
        risk_art = updated.latest_artifact("risk_assessment")
        self.assertIsNotNone(risk_art)
        self.assertEqual(risk_art.payload["risk"], RiskLevel.HIGH.value)
        self.assertTrue(
            any(
                ev.type == AgentEventType.TASK_RELEASED and ev.task_id == "t-intent"
                for ev in updated.events
            )
        )

    def test_skill_library_medium_risk_and_crlf_frontmatter(self):
        medium_names = CareHarborSkillLibrary.response_skill_names(IntentType.CHAT, RiskLevel.MEDIUM, "最近压力好大")
        self.assertIn("supportive_response_baseline", medium_names)
        self.assertIn("referral_resource_guidance", medium_names)
        low_names = CareHarborSkillLibrary.response_skill_names(IntentType.CHAT, RiskLevel.LOW, "今天天气不错")
        self.assertEqual(low_names, [])
        meta, body = _split_frontmatter(
            "---\r\nname: demo\r\ndescription: test\r\n---\r\nHello\r\nWorld\r\n",
            Path("demo/SKILL.md"),
        )
        self.assertEqual(meta["name"], "demo")
        self.assertEqual(body, "Hello\nWorld")

    def test_langgraph_compiled_graph_is_cached(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        settings = Settings(_env_file=None, ai_provider="mock", agent_framework="langgraph", knowledge_vector_enabled=False)
        with Session(engine) as db, patch.object(RedisShortTermMemoryStore, "_connect", return_value=None):
            rt1 = LangGraphAgentRuntimeService(db, settings)
            rt2 = LangGraphAgentRuntimeService(db, settings)
            self.assertIs(rt1.graph, rt2.graph)
        engine.dispose()

    def test_retrieval_confidence_hotlines_and_multi_fact_all_check(self):
        self.assertTrue(
            has_exact_fact_evidence("心理援助热线电话是多少", "可拨打 12356 或 400-161-9995 心理援助热线。")
        )
        # Query asks for both phone and office hours -> phone alone is insufficient
        self.assertFalse(
            has_exact_fact_evidence("心理中心电话和值班时间是多少", "心理中心电话为 010-12345678。")
        )
        self.assertTrue(
            has_exact_fact_evidence(
                "心理中心电话和值班时间是多少",
                "心理中心电话为 010-12345678，值班时间为周一至周五 08:30-17:30。",
            )
        )

    def test_knowledge_empty_corpus_short_circuit_and_atomic_ingest_failure(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(
                _env_file=None,
                ai_provider="mock",
                knowledge_vector_enabled=True,
                knowledge_vector_required=True,
                chroma_persist_dir=str(Path(tmpdir) / "chroma"),
                chroma_snapshot_dir=str(Path(tmpdir) / "snap"),
            )
            with Session(engine) as db:
                svc = KnowledgeService(db, settings)
                with patch.object(svc.vector_store, "embed_query", side_effect=AssertionError("should not embed on empty corpus")):
                    decision = svc.retrieve_with_confidence("测试查询", top_k=3)
                    self.assertEqual(decision.results, [])

                # Pre-populate a source, then fail embedding on update -> old DB rows must remain intact
                db.add(KnowledgeChunk(source="notes.md", source_index=0, content="原始内容保留"))
                db.commit()
                with patch.object(svc.vector_store, "embed_texts", side_effect=VectorStoreUnavailable("embed offline")):
                    with self.assertRaises(VectorStoreUnavailable):
                        svc.ingest("notes.md", "新内容")
                remaining = db.query(KnowledgeChunk).filter_by(source="notes.md").all()
                self.assertEqual(len(remaining), 1)
                self.assertEqual(remaining[0].content, "原始内容保留")
        engine.dispose()


class SecurityOpsOptimizationTests(unittest.TestCase):
    def tearDown(self):
        reset_auth_rate_limiter()

    def test_middleware_413_headers_and_prod_docs_hidden(self):
        app = FastAPI()
        app.add_middleware(KnowledgeBodyLimit)
        app.add_middleware(SecurityAndCacheHeadersMiddleware)

        @app.post("/api/admin/knowledge")
        def _kb(payload: dict):
            return {"ok": True}

        @app.post("/api/auth/login")
        def _login(payload: dict):
            return {"ok": True}

        with TestClient(app) as client:
            r_small = client.post("/api/auth/login", json={"username": "u", "password": "p"})
            self.assertEqual(r_small.status_code, 200)
            self.assertEqual(r_small.headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(r_small.headers.get("x-frame-options"), "DENY")
            self.assertIn("script-src 'self'", r_small.headers.get("content-security-policy", ""))
            self.assertEqual(r_small.headers.get("cache-control"), "no-store")

            # Oversized generic API payload (>256 KiB) -> clean 413 JSON, NOT 400
            r_api_big = client.post("/api/auth/login", json={"username": "u", "password": "x" * (300 * 1024)})
            self.assertEqual(r_api_big.status_code, 413)
            self.assertIn("detail", r_api_big.json())

            # Oversized knowledge payload (>6 MiB) -> clean 413 JSON
            r_kb_big = client.post("/api/admin/knowledge", json={"source": "a.md", "content": "A" * (6 * 1024 * 1024 + 100)})
            self.assertEqual(r_kb_big.status_code, 413)

        prod_settings = Settings(_env_file=None, app_environment="production")
        with patch("app.main.get_settings", return_value=prod_settings):
            prod_app = create_app()
            self.assertIsNone(prod_app.docs_url)
            self.assertIsNone(prod_app.redoc_url)
            self.assertIsNone(prod_app.openapi_url)

    def test_auth_rate_limiter_triggers_429(self):
        reset_auth_rate_limiter()
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            db.add(
                UserAccount(
                    username="alice",
                    display_name="Alice",
                    password_hash=hash_password("CorrectPassword123!"),
                    roles_csv="ROLE_USER",
                )
            )
            db.commit()
            for _ in range(12):
                with self.assertRaises(HTTPException) as ctx:
                    authenticate_credentials("alice", "wrong-pass", db, client_ip="10.0.0.99")
                self.assertEqual(ctx.exception.status_code, 401)
            with self.assertRaises(HTTPException) as blocked:
                authenticate_credentials("alice", "CorrectPassword123!", db, client_ip="10.0.0.99")
            self.assertEqual(blocked.exception.status_code, 429)
            self.assertIn("Retry-After", blocked.exception.headers or {})
        engine.dispose()

    def test_bootstrap_production_guards_and_run_studio_prod_secret(self):
        prod = Settings(
            _env_file=None,
            app_environment="production",
            auth_allow_basic=False,
            auth_token_secret="A" * 40,
            bootstrap_admin_username="custom_admin",
            bootstrap_student_username="custom_student",
            bootstrap_admin_password="SameStrongPassword123!",
            bootstrap_student_password="SameStrongPassword123!",
            alert_email_delivery_mode="smtp",
            tool_queue_enabled=True,
            smtp_host="smtp.example.com",
            alert_email_from="alerts@example.com",
            alert_email_to="duty@example.com",
            smtp_use_tls=False,
            smtp_use_ssl=False,
        )
        with self.assertRaises(RuntimeError):
            _validate_bootstrap_credentials(prod)

        renamed_admin = UserAccount(
            username="renamed_superadmin",
            display_name="Admin",
            password_hash=hash_password("admin123"),
        )
        with self.assertRaises(RuntimeError):
            _validate_production_accounts([renamed_admin], prod)

        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        with Session(engine) as db, patch("app.core.bootstrap.get_settings", return_value=prod):
            with self.assertRaises(RuntimeError) as exc:
                seed_data(db)
            self.assertIn("TLS or SSL", str(exc.exception))
        engine.dispose()

        env = {"APP_ENVIRONMENT": "production"}
        run_studio.configure_studio_env(env)
        self.assertNotIn("AUTH_TOKEN_SECRET", env)

    def test_excel_sanitization_and_alert_preserves_acknowledged(self):
        sanitized = sanitize_excel_cell('=HYPERLINK("http://evil")\x00\x0b')
        self.assertTrue(sanitized.startswith("'="))
        self.assertNotIn("\x00", sanitized)
        self.assertNotIn("\x0b", sanitized)

        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = Path(tmpdir) / "ledger.xlsx"
            settings = Settings(
                _env_file=None,
                excel_path=str(xlsx_path),
                alert_email_delivery_mode="log",
            )
            with Session(engine) as db:
                user = UserAccount(username="stu", display_name="=CMD()", password_hash="x", roles_csv="ROLE_USER")
                db.add(user)
                db.flush()
                sess = ChatSession(user_id=user.id, public_id="s-xlsx", title="t")
                db.add(sess)
                db.flush()
                report = PsychologicalReport(
                    user_id=user.id,
                    session_id=sess.id,
                    summary="+SUM(A1:A2)\x00",
                    content="risk",
                    intent="RISK",
                    emotion="HIGH_RISK",
                    emotion_score=4,
                    confidence=0.95,
                    risk_level="HIGH",
                )
                db.add(report)
                db.commit()

                tool_svc = ToolOrchestrationService(db, settings)
                rec = tool_svc.write_excel(report)
                self.assertEqual(rec.status, "SUCCESS")
                wb = load_workbook(xlsx_path)
                ws = wb.active
                row_vals = [ws.cell(row=2, column=col).value for col in range(1, ws.max_column + 1)]
                self.assertTrue(any(isinstance(v, str) and v.startswith("'+SUM") for v in row_vals))

                case = tool_svc.create_case(report)
                tool_svc.acknowledge_case(case.id, actor="counselor_a", note="已联系辅导员")
                self.assertEqual(db.get(RiskCase, case.id).status, RiskCaseStatus.ACKNOWLEDGED.value)
                tool_svc.send_case_alert(case)
                db.refresh(case)
                self.assertEqual(case.status, RiskCaseStatus.ACKNOWLEDGED.value)
        engine.dispose()

    def test_tool_queue_worker_stop_releases_owned_lease(self):
        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        with factory() as db:
            user = UserAccount(username="qstu", display_name="Q", password_hash="x", roles_csv="ROLE_USER")
            db.add(user)
            db.flush()
            sess = ChatSession(user_id=user.id, public_id="s-q", title="t")
            db.add(sess)
            db.flush()
            report = PsychologicalReport(
                user_id=user.id,
                session_id=sess.id,
                summary="s",
                content="c",
                intent="RISK",
                emotion="HIGH_RISK",
                emotion_score=4,
                confidence=0.95,
                risk_level="HIGH",
            )
            db.add(report)
            db.flush()
            job = ToolJob(
                kind=ToolJobKind.EXCEL_REPORT.value,
                report_id=report.id,
                status=ToolJobStatus.RUNNING.value,
                last_error="worker-lease-token",
            )
            db.add(job)
            db.commit()
            job_id = job.id

        settings = Settings(_env_file=None, tool_queue_enabled=True)
        with patch("app.services.tool_queue.SessionLocal", factory):
            worker = ToolQueueWorker(settings)
            worker._active_leases[job_id] = "worker-lease-token"
            worker.stop()
        with factory() as db:
            refreshed = db.get(ToolJob, job_id)
            self.assertEqual(refreshed.status, ToolJobStatus.PENDING.value)
            self.assertEqual(refreshed.last_error, "Worker shutdown released lease")
        engine.dispose()

    def test_mcp_env_allowlist_and_server_validation_audit(self):
        with patch.dict(
            os.environ,
            {
                "AUTH_TOKEN_SECRET": "super-secret-value",
                "OPENAI_API_KEY": "sk-secret",
                "EMBEDDING_API_KEY": "emb-secret",
                "DATABASE_URL": "sqlite:///:memory:",
                "EXCEL_PATH": "/tmp/test.xlsx",
            },
            clear=False,
        ):
            env = _build_mcp_subprocess_env(Path(__file__).resolve().parents[1])
            self.assertNotIn("AUTH_TOKEN_SECRET", env)
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("EMBEDDING_API_KEY", env)
            self.assertEqual(env.get("DATABASE_URL"), "sqlite:///:memory:")
            self.assertEqual(env.get("EXCEL_PATH"), "/tmp/test.xlsx")

        with self.assertRaises(RuntimeError):
            mcp_server._validate_actor("   ")
        with self.assertRaises(RuntimeError):
            mcp_server._validate_note("x" * 2001)

        engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = Settings(_env_file=None, excel_path=str(Path(tmpdir) / "mcp.xlsx"))
            with factory() as db:
                user = UserAccount(username="mstu", display_name="M", password_hash="x", roles_csv="ROLE_USER")
                db.add(user)
                db.flush()
                sess = ChatSession(user_id=user.id, public_id="s-mcp", title="t")
                db.add(sess)
                db.flush()
                report = PsychologicalReport(
                    user_id=user.id,
                    session_id=sess.id,
                    summary="s",
                    content="c",
                    intent="RISK",
                    emotion="HIGH_RISK",
                    emotion_score=4,
                    confidence=0.95,
                    risk_level="HIGH",
                )
                db.add(report)
                db.commit()
                report_id = report.id

            with (
                patch.object(mcp_server, "SessionLocal", factory),
                patch.object(mcp_server, "get_settings", return_value=settings),
                patch.object(mcp_server, "_ensure_schema", return_value=None),
            ):
                res = mcp_server.careharbor_excel_report(report_id)
                self.assertTrue(res.startswith("success:"))

            with factory() as db:
                audits = db.query(ToolAuditRecord).filter_by(report_id=report_id, tool_name=ToolJobKind.EXCEL_REPORT.value).all()
                self.assertEqual(len(audits), 1)
                self.assertEqual(audits[0].status, "SUCCESS")
        engine.dispose()


class ApiTraceBenchmarkOptimizationTests(unittest.TestCase):
    def tearDown(self):
        clear_knowledge_runtime_cache()
        clear_vector_store_cache()

    def test_utc_datetime_serialization_and_trace_compaction(self):
        ts = datetime(2026, 5, 1, 12, 30, 45)
        rep = ReportResponse(
            id=1,
            sessionId="s1",
            username="stu",
            displayName="Student",
            content="c",
            intent="CONSULT",
            emotion="ANXIOUS",
            emotionScore=2,
            riskLevel="MEDIUM",
            confidence=0.9,
            summary="ok",
            createdAt=ts,
        )
        self.assertTrue(rep.model_dump(mode="json")["createdAt"].endswith("Z"))

        msg = ConversationMessageResponse(role="USER", content="hi", createdAt=ts)
        self.assertTrue(msg.model_dump(mode="json")["createdAt"].endswith("Z"))

        case = RiskCaseResponse(
            id=1,
            reportId=1,
            riskLevel="HIGH",
            status="OPEN",
            owner="counselor",
            summary="s",
            handoffSummary="h",
            acknowledgedBy=None,
            acknowledgedAt=None,
            createdAt=ts,
            updatedAt=ts,
        )
        self.assertTrue(case.model_dump(mode="json")["createdAt"].endswith("Z"))

        trace_dto = AgentRunTraceResponse(
            id=1,
            sessionId="s1",
            reportId=1,
            username="stu",
            intent="CHAT",
            riskLevel="LOW",
            originalInput="hi",
            sanitizedInput="hi",
            memoryBrief="",
            agentSteps=[],
            retrievedKnowledge=[],
            responseMessages=[],
            assessment={},
            createdAt=ts,
        )
        self.assertTrue(trace_dto.model_dump(mode="json")["createdAt"].endswith("Z"))

        compacted = _compact_artifact_payload(
            {
                "retrievedKnowledge": [{"source": "a.md", "content": "X" * 1000, "score": 0.9}],
                "messages": [{"role": "user", "content": "Y" * 1000}],
                "modelHistory": [{"role": "assistant", "content": "Z" * 1000}],
                "skillContext": "S" * 5000,
                "note": "N" * 2000,
            }
        )
        self.assertNotIn("retrievedKnowledge", compacted)
        self.assertEqual(compacted["retrievedKnowledgeCount"], 1)
        self.assertEqual(compacted["messageCount"], 1)
        self.assertEqual(compacted["modelHistoryCount"], 1)
        self.assertEqual(compacted["skillContextChars"], 5000)
        self.assertLessEqual(len(compacted["note"]), 800)

    def test_admin_http_routes_pagination_404_503_and_builtin_guard(self):
        app = FastAPI()
        app.add_middleware(KnowledgeBodyLimit)
        app.add_middleware(SecurityAndCacheHeadersMiddleware)
        app.include_router(router)
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        factory = sessionmaker(engine)
        settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
            agent_framework="custom",
        )

        def override():
            with factory() as db:
                yield db

        app.dependency_overrides[get_db] = override
        with factory() as db:
            admin = UserAccount(username="adm", password_hash="x", roles_csv="ROLE_ADMIN,ROLE_USER", display_name="Admin")
            student = UserAccount(username="stu", password_hash="x", roles_csv="ROLE_USER", display_name="Stu")
            db.add_all([admin, student])
            db.flush()
            sess = ChatSession(user_id=student.id, public_id="conv-1", title="hello")
            db.add(sess)
            db.flush()
            db.add(ChatMessage(user_id=student.id, session_id=sess.id, role="USER", content="你好"))
            db.add_all(
                [
                    PsychologicalReport(
                        user_id=student.id,
                        session_id=sess.id,
                        summary="high1",
                        content="c",
                        intent="RISK",
                        emotion="HIGH_RISK",
                        emotion_score=4,
                        confidence=0.95,
                        risk_level="HIGH",
                    ),
                    PsychologicalReport(
                        user_id=student.id,
                        session_id=sess.id,
                        summary="low1",
                        content="c",
                        intent="CHAT",
                        emotion="NEUTRAL",
                        emotion_score=0,
                        confidence=0.8,
                        risk_level="LOW",
                    ),
                ]
            )
            db.commit()
            admin_headers = {"Authorization": "Bearer " + create_access_token(admin, settings)}

        with (
            patch("app.api.routes.get_settings", return_value=settings),
            patch("app.core.security.get_settings", return_value=settings),
            patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
            TestClient(app) as client,
        ):
            high_only = client.get("/api/admin/reports?riskLevel=HIGH&limit=1&offset=0", headers=admin_headers)
            self.assertEqual(high_only.status_code, 200)
            self.assertEqual(len(high_only.json()), 1)
            self.assertEqual(high_only.json()[0]["riskLevel"], "HIGH")

            missing_notes = client.get("/api/admin/cases/999999/notes", headers=admin_headers)
            self.assertEqual(missing_notes.status_code, 404)

            conflict = client.post(
                "/api/admin/knowledge",
                headers=admin_headers,
                json={"source": "Risk-Policy.md", "content": "overwrite attempt"},
            )
            self.assertEqual(conflict.status_code, 409)

            conv = client.get("/api/admin/conversations/conv-1", headers=admin_headers)
            self.assertEqual(conv.status_code, 200)
            self.assertEqual(len(conv.json()["messages"]), 1)

            upload = client.post(
                "/api/admin/knowledge/file",
                headers=admin_headers,
                files={"file": ("campus-guide.txt", "校园心理中心预约指南内容".encode("utf-8"), "text/plain")},
            )
            self.assertEqual(upload.status_code, 200)
            self.assertEqual(upload.json()["source"], "campus-guide.txt")

            # rebuild-vector returns 503 when vector store is disabled, 200 when operational
            rebuild_disabled = client.post("/api/admin/knowledge/rebuild-vector", headers=admin_headers)
            self.assertEqual(rebuild_disabled.status_code, 503)
            with patch.object(KnowledgeService, "rebuild_vector_index", return_value={"rebuilt": 1}):
                rebuild_ok = client.post("/api/admin/knowledge/rebuild-vector", headers=admin_headers)
                self.assertEqual(rebuild_ok.status_code, 200)

            backup_disabled = client.post("/api/admin/knowledge/backup", headers=admin_headers)
            self.assertEqual(backup_disabled.status_code, 503)
            with patch.object(KnowledgeService, "backup_vector_index", return_value="snap-1"):
                backup_ok = client.post("/api/admin/knowledge/backup", headers=admin_headers)
                self.assertEqual(backup_ok.status_code, 200)

            status_resp = client.get("/api/agent/status", headers=admin_headers)
            self.assertEqual(status_resp.status_code, 200)
            body = status_resp.json()
            self.assertEqual(body["agentFramework"]["active"], "custom")
            self.assertTrue(body["collaboration"]["fixedWorkflow"])
            agent_names = [a["name"] if isinstance(a, dict) else a for a in body["agents"]]
            self.assertIn("RiskGuardianAgent", agent_names)

            with patch.object(KnowledgeService, "ingest", side_effect=VectorStoreUnavailable("chroma down")):
                err503 = client.post(
                    "/api/admin/knowledge",
                    headers=admin_headers,
                    json={"source": "custom-note.md", "content": "hello"},
                )
                self.assertEqual(err503.status_code, 503)

        engine.dispose()

    def test_benchmark_script_labels_and_proxy_bypass(self):
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark-e2e-live.py"
        spec = importlib.util.spec_from_file_location("benchmark_e2e_live_check", script_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)

        self.assertEqual(mod._run_label("mock", "custom", "single"), "mock-custom")
        self.assertEqual(mod._run_label("mock", "event_driven_multi_agent", "parallel"), "mock-parallel")

        captured = {}

        def _fake_get(url, **kwargs):
            captured["url"] = url
            captured["kwargs"] = kwargs
            return httpx.Response(200)

        with patch.object(mod.httpx, "get", side_effect=_fake_get):
            self.assertTrue(mod.ollama_reachable("http://127.0.0.1:11434"))
        self.assertIs(captured["kwargs"].get("trust_env"), False)


if __name__ == "__main__":
    unittest.main()
