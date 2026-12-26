import asyncio
import json
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from app.agents.coordinator import EventDrivenCoordinator
from app.agents.events import (
    AgentArtifact,
    AgentEventType,
    AgentTask,
    AgentTurnResult,
    CollaborationBlackboard,
    TaskPriority,
)
from app.agents.registry import AgentCapability, AgentDecision, AgentProfile, AgentRegistry
from app.core.config import Settings
from app.core.enums import RiskLevel
from app.harness.runner import configure_environment
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient
from app.services.chat import ChatService


class HarnessEnvironmentIsolationTests(unittest.TestCase):
    def test_configure_environment_forces_confidence_disabled(self):
        previous = os.environ.get("KNOWLEDGE_CONFIDENCE_ENABLED")
        os.environ["KNOWLEDGE_CONFIDENCE_ENABLED"] = "true"
        try:
            configure_environment()
            self.assertEqual(os.environ.get("KNOWLEDGE_CONFIDENCE_ENABLED"), "false")
            self.assertEqual(os.environ.get("ALERT_EMAIL_DELIVERY_MODE"), "log")
        finally:
            if previous is None:
                os.environ.pop("KNOWLEDGE_CONFIDENCE_ENABLED", None)
            else:
                os.environ["KNOWLEDGE_CONFIDENCE_ENABLED"] = previous


class AiClientResilienceTests(unittest.TestCase):
    def _openai_settings(self, base_url="https://api.example.com/v1///", retries=2):
        return Settings(
            _env_file=None,
            ai_provider="openai",
            openai_base_url=base_url,
            openai_api_key="test-key",
            openai_model="gpt-4o-mini",
            ai_max_retries=retries,
            ai_retry_backoff_seconds=0.0,
        )

    def test_base_url_normalization_avoids_double_slash(self):
        captured_urls = []

        def fake_post(url, **kwargs):
            captured_urls.append(url)
            req = httpx.Request("POST", url)
            if url.endswith("/chat/completions"):
                return httpx.Response(
                    200,
                    request=req,
                    json={"choices": [{"message": {"content": "ok-openai"}}]},
                )
            return httpx.Response(
                200,
                request=req,
                json={"message": {"content": "ok-ollama"}},
            )

        openai_client = AiClient(self._openai_settings("https://api.example.com/v1///"), retry_backoff_seconds=0.0)
        ollama_settings = Settings(
            _env_file=None,
            ai_provider="ollama",
            ollama_base_url="http://127.0.0.1:11434///",
            ollama_model="qwen2.5:7b",
        )
        ollama_client = AiClient(ollama_settings)
        msg = [AiMessage(role="user", content="hello")]

        with patch("app.services.ai.httpx.post", side_effect=fake_post):
            self.assertEqual(openai_client.complete(msg), "ok-openai")
            self.assertEqual(ollama_client.complete(msg), "ok-ollama")

        self.assertEqual(captured_urls[0], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured_urls[1], "http://127.0.0.1:11434/api/chat")
        self.assertIsNotNone(openai_client.last_telemetry)
        self.assertTrue(openai_client.last_telemetry["usage"]["estimated"])
        self.assertEqual(openai_client.last_telemetry["provider"], "openai")
        self.assertEqual(ollama_client.last_telemetry["provider"], "ollama")

    def test_openai_retries_on_retryable_status_and_timeout(self):
        calls = {"count": 0}
        sleeps = []

        def fake_post(url, **kwargs):
            calls["count"] += 1
            req = httpx.Request("POST", url)
            if calls["count"] == 1:
                raise httpx.ReadTimeout("timed out", request=req)
            if calls["count"] == 2:
                return httpx.Response(429, request=req, json={"error": "rate limit"})
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [{"message": {"content": "recovered"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
                },
            )

        client = AiClient(self._openai_settings(retries=2), retry_backoff_seconds=0.01)
        with (
            patch("app.services.ai.httpx.post", side_effect=fake_post),
            patch("app.services.ai.time.sleep", side_effect=lambda d: sleeps.append(d)),
        ):
            result = client.complete([AiMessage(role="user", content="ping")])

        self.assertEqual(result, "recovered")
        self.assertEqual(calls["count"], 3)
        self.assertEqual(sleeps, [0.01, 0.02])
        self.assertEqual(client.last_telemetry["attempts"], 3)
        self.assertFalse(client.last_telemetry["usage"]["estimated"])
        self.assertEqual(client.last_telemetry["usage"]["total_tokens"], 17)

    def test_openai_does_not_retry_non_retryable_400(self):
        calls = {"count": 0}

        def fake_post(url, **kwargs):
            calls["count"] += 1
            req = httpx.Request("POST", url)
            return httpx.Response(400, request=req, json={"error": "bad request"})

        client = AiClient(self._openai_settings(retries=2), retry_backoff_seconds=0.0)
        with patch("app.services.ai.httpx.post", side_effect=fake_post):
            with self.assertRaises(httpx.HTTPStatusError):
                client.complete([AiMessage(role="user", content="ping")])
        self.assertEqual(calls["count"], 1)

    def test_openai_stream_handles_empty_choices_and_usage_only_chunk(self):
        sse_lines = [
            'data: {"choices": [{"delta": {"content": "你好"}}]}',
            'data: {"choices": []}',
            'data: {"choices": [{"delta": {}}]}',
            'data: {"choices": [{"delta": {"content": "，心港"}}]}',
            'data: {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}}',
            "data: [DONE]",
        ]

        class FakeStreamResponse:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            async def aiter_lines(self):
                for line in sse_lines:
                    yield line

        class FakeAsyncClient:
            def __init__(self, **kwargs):
                self.captured_url = None

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            def stream(self, method, url, **kwargs):
                self.captured_url = url
                return FakeStreamResponse()

        client = AiClient(self._openai_settings("https://api.example.com/v1/"))

        async def collect():
            return [tok async for tok in client.stream([AiMessage(role="user", content="hi")])]

        with patch("app.services.ai.httpx.AsyncClient", FakeAsyncClient):
            tokens = asyncio.run(collect())

        self.assertEqual("".join(tokens), "你好，心港")
        self.assertIsNotNone(client.last_telemetry)
        self.assertEqual(client.last_telemetry["mode"], "stream")
        self.assertFalse(client.last_telemetry["usage"]["estimated"])
        self.assertEqual(client.last_telemetry["usage"]["total_tokens"], 28)


class AsyncChatNonBlockingTests(unittest.TestCase):
    def test_stream_chat_runs_harness_in_threadpool_without_blocking_event_loop(self):
        harness_thread_ids = []
        main_thread_id = threading.get_ident()

        class SlowHarness:
            def run(self, user, request):
                harness_thread_ids.append(threading.get_ident())
                time.sleep(0.08)
                return SimpleNamespace(
                    session=SimpleNamespace(public_id="sess-async"),
                    risk_level=RiskLevel.LOW.value,
                    knowledge_refused=False,
                    response_messages=[AiMessage(role="user", content="hello")],
                    report_id=None,
                    tool_plan=SimpleNamespace(report_id=None),
                    termination="ACCEPTED",
                )

            async def dispatch_tools(self, tool_plan):
                return []

            def save_assistant_message(self, user, session, content):
                return None

        class StubAi:
            async def stream(self, messages):
                yield "hello world"

        service = ChatService.__new__(ChatService)
        service.settings = Settings(_env_file=None, ai_provider="mock")
        service.agent_harness = SlowHarness()
        service.ai = StubAi()
        service.last_stream_telemetry = None

        ticks = []

        async def ticker():
            for i in range(3):
                await asyncio.sleep(0.015)
                ticks.append(i)

        async def consume():
            return [
                chunk
                async for chunk in service.stream_chat(
                    SimpleNamespace(username="student"),
                    SimpleNamespace(sessionId=None, message="hello"),
                )
            ]

        async def run_both():
            chunks, _ = await asyncio.gather(consume(), ticker())
            return chunks

        chunks = asyncio.run(run_both())
        self.assertEqual(len(ticks), 3)
        self.assertEqual(len(harness_thread_ids), 1)
        self.assertNotEqual(harness_thread_ids[0], main_thread_id)
        self.assertIsNotNone(service.last_stream_telemetry)
        self.assertGreaterEqual(service.last_stream_telemetry["harness_ms"], 50.0)
        self.assertGreaterEqual(service.last_stream_telemetry["total_ms"], service.last_stream_telemetry["ttft_ms"])

        # Ensure zero internal telemetry or risk labels leak into SSE payloads
        for chunk in chunks:
            data_line = next(line for line in chunk.splitlines() if line.startswith("data: "))
            payload = json.loads(data_line.removeprefix("data: "))
            self.assertTrue(set(payload.keys()).issubset({"sessionId", "type", "content", "message"}))
            self.assertNotIn("harness_ms", chunk)
            self.assertNotIn("ttft_ms", chunk)


class ParallelCoordinatorTests(unittest.TestCase):
    def _make_coordinator_agent(self):
        return SimpleNamespace(
            name="CoordinatorAgent",
            root_task=lambda board: AgentTask(
                id="task:root",
                title="Resolve user turn",
                description=board.user_input,
                priority=TaskPriority.NORMAL,
                metadata={"kind": "root"},
            ),
            remember_acceptance=lambda artifact_id, reason: None,
        )

    def test_parallel_fan_out_accelerates_independent_agents_and_records_duration_ms(self):
        class SlowAgent:
            def __init__(self, name, capability, artifact_kind, payload, delay=0.08):
                self.profile = AgentProfile(
                    name=name,
                    capabilities=frozenset({capability}),
                    system_prompt=f"{name} prompt",
                    memory_policy="private",
                    model_profile=name,
                )
                self.artifact_kind = artifact_kind
                self.payload = payload
                self.delay = delay
                self.thread_id = None

            def decide(self, task, board):
                if board.latest_artifact(self.artifact_kind):
                    return AgentDecision(False, reason="already produced")
                return AgentDecision(True, 0.9, f"{self.profile.name} claims")

            def act(self, task, board):
                self.thread_id = threading.get_ident()
                time.sleep(self.delay)
                return AgentTurnResult(
                    artifacts=(
                        AgentArtifact(
                            id=f"{self.profile.name}:{self.artifact_kind}",
                            owner=self.profile.name,
                            kind=self.artifact_kind,
                            payload=self.payload,
                            task_id=task.id,
                        ),
                    )
                )

        def run_with_parallel(enabled: bool):
            a = SlowAgent("UnderstandingAgent", AgentCapability.UNDERSTANDING, "intent", {"intent": "CHAT"}, delay=0.08)
            b = SlowAgent("SafetyAgent", AgentCapability.SAFETY, "risk", {"risk": "LOW"}, delay=0.08)
            settings = SimpleNamespace(
                agent_max_rounds=1,
                agent_max_claims_per_round=4,
                agent_max_claims_per_agent=1,
                agent_final_acceptance_min_confidence=0.6,
                agent_parallel_claims_enabled=enabled,
            )
            board = CollaborationBlackboard(turn_id="t1", user_input="hello", model_input="hello")
            started = time.perf_counter()
            result = EventDrivenCoordinator(AgentRegistry([a, b]), self._make_coordinator_agent(), settings).run(board)
            elapsed = time.perf_counter() - started
            return result, elapsed, a, b

        serial_board, serial_elapsed, _, _ = run_with_parallel(False)
        parallel_board, parallel_elapsed, agent_a, agent_b = run_with_parallel(True)

        # Deterministic artifact ordering must be identical
        self.assertEqual(
            [art.id for art in serial_board.artifacts],
            [art.id for art in parallel_board.artifacts],
        )
        # Parallel run must actually overlap and finish significantly faster than serial sum
        self.assertLess(parallel_elapsed, serial_elapsed * 0.8)
        self.assertNotEqual(agent_a.thread_id, agent_b.thread_id)

        # durationMs must be recorded in TASK_CLOSED and ARTIFACT_PUBLISHED event metadata
        closed_events = [e for e in parallel_board.events if e.type == AgentEventType.TASK_CLOSED]
        self.assertEqual(len(closed_events), 2)
        for ev in closed_events:
            self.assertIn("durationMs", ev.metadata)
            self.assertGreaterEqual(ev.metadata["durationMs"], 50.0)
            self.assertTrue(ev.metadata.get("parallel"))

    def test_context_agent_with_db_permissions_is_never_parallelized(self):
        main_thread = threading.get_ident()
        context_threads = []

        class FakeContextAgent:
            profile = AgentProfile(
                name="ContextAgent",
                capabilities=frozenset({AgentCapability.CONTEXT}),
                tool_permissions=frozenset({"mysql.messages", "rag.retrieve"}),
            )

            def decide(self, task, board):
                return AgentDecision(True, 0.9, "needs context")

            def act(self, task, board):
                context_threads.append(threading.get_ident())
                return AgentTurnResult()

        coordinator = EventDrivenCoordinator(
            AgentRegistry([FakeContextAgent()]),
            self._make_coordinator_agent(),
            SimpleNamespace(
                agent_max_rounds=1,
                agent_max_claims_per_round=4,
                agent_max_claims_per_agent=1,
                agent_final_acceptance_min_confidence=0.6,
                agent_parallel_claims_enabled=True,
            ),
        )
        task = AgentTask(
            id="task:gather-context",
            title="Gather context",
            required_capabilities=frozenset({AgentCapability.CONTEXT.value}),
            metadata={"kind": "context"},
        )
        self.assertFalse(coordinator._is_parallel_safe(task, FakeContextAgent()))
        board = CollaborationBlackboard(turn_id="t2").add_task(task)
        board = coordinator._execute_single(
            board,
            task,
            SimpleNamespace(agent=FakeContextAgent(), decision=AgentDecision(True, 0.9, "ok")),
            {"ContextAgent": 0},
        )
        self.assertEqual(context_threads, [main_thread])


if __name__ == "__main__":
    unittest.main()
