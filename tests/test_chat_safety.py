import asyncio
import json
import unittest
from types import SimpleNamespace

from app.core.enums import RiskLevel
from app.services.chat import ChatService, high_risk_safe_response


class ExplodingStreamAi:
    async def stream(self, messages):
        raise AssertionError("HIGH risk responses must not stream unreviewed model output")
        yield  # pragma: no cover


class RecordingHarness:
    def __init__(self, calls):
        self.calls = calls
        self.saved = ""

    def run(self, user, request):
        self.calls.append("run")
        return SimpleNamespace(
            session=SimpleNamespace(public_id="session-1"),
            risk_level=RiskLevel.HIGH.value,
            response_messages=[],
            report_id=7,
            tool_plan=SimpleNamespace(report_id=7),
        )

    async def dispatch_tools(self, tool_plan):
        self.calls.append("dispatch")
        return ["queued"]

    def save_assistant_message(self, user, session, content):
        self.calls.append("save")
        self.saved = content


class ChatSafetyTests(unittest.TestCase):
    def test_high_risk_dispatches_tools_before_deterministic_response(self):
        calls = []
        harness = RecordingHarness(calls)
        service = ChatService.__new__(ChatService)
        service.agent_harness = harness
        service.ai = ExplodingStreamAi()
        user = SimpleNamespace(username="student")
        request = SimpleNamespace(sessionId=None)

        async def collect():
            return [chunk async for chunk in service.stream_chat(user, request)]

        chunks = asyncio.run(collect())
        payloads = []
        for chunk in chunks:
            data_line = next(line for line in chunk.splitlines() if line.startswith("data: "))
            payloads.append(json.loads(data_line.removeprefix("data: ")))
        response = "".join(item.get("content", "") for item in payloads if item["type"] == "token")

        self.assertEqual(calls[:2], ["run", "dispatch"])
        self.assertEqual(response, high_risk_safe_response())
        self.assertEqual(harness.saved, high_risk_safe_response())
        self.assertIn("当地紧急服务", response)
        self.assertNotIn("风险等级", response)

    def test_low_confidence_uses_deterministic_refusal_message(self):
        calls = []
        harness = RecordingHarness(calls)
        harness.run = lambda user, request: SimpleNamespace(
            session=SimpleNamespace(public_id="session-2"),
            risk_level=RiskLevel.LOW.value,
            knowledge_refused=True,
            response_messages=[],
            report_id=8,
            tool_plan=SimpleNamespace(report_id=8),
        )
        service = ChatService.__new__(ChatService)
        service.settings = SimpleNamespace(
            knowledge_confidence_refusal_message="当前知识库没有可靠答案。"
        )
        service.agent_harness = harness
        service.ai = ExplodingStreamAi()

        async def collect():
            return [
                chunk
                async for chunk in service.stream_chat(
                    SimpleNamespace(username="student"),
                    SimpleNamespace(sessionId=None),
                )
            ]

        chunks = asyncio.run(collect())
        response = ""
        for chunk in chunks:
            data_line = next(line for line in chunk.splitlines() if line.startswith("data: "))
            payload = json.loads(data_line.removeprefix("data: "))
            response += payload.get("content", "") if payload["type"] == "token" else ""

        self.assertEqual(response, "当前知识库没有可靠答案。")
        self.assertEqual(harness.saved, "当前知识库没有可靠答案。")


if __name__ == "__main__":
    unittest.main()
