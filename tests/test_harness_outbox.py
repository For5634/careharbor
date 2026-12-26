import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.harness import CareHarborAgentHarness
from app.agents.runtime import AgentRunResult
from app.core.database import Base
from app.core.enums import EmotionLabel, IntentType, RiskLevel
from app.models.entities import PsychologicalReport, ToolJob, UserAccount
from app.schemas.dtos import ChatRequest
from app.services.assessment import PsychologyAssessment
from app.services.privacy import PrivacySanitizer


class MemoryStub:
    def append(self, session_public_id, role, content):
        return None


class HarnessOutboxTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.db = sessionmaker(bind=self.engine)()
        self.user = UserAccount(
            username="student",
            display_name="Student",
            password_hash="unused",
            roles_csv="ROLE_USER",
        )
        self.db.add(self.user)
        self.db.commit()
        self.settings = SimpleNamespace(tool_queue_enabled=True, tool_queue_max_attempts=3)
        self.harness = CareHarborAgentHarness.__new__(CareHarborAgentHarness)
        self.harness.db = self.db
        self.harness.settings = self.settings
        self.harness.privacy = PrivacySanitizer()
        self.harness.memory = MemoryStub()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def test_report_and_high_risk_jobs_exist_before_run_returns(self):
        runtime = SimpleNamespace(run=lambda *args: high_risk_run())
        with patch("app.agents.harness.create_agent_runtime", return_value=runtime):
            outcome = self.harness.run(self.user, ChatRequest(message="我打算伤害别人"))

        jobs = self.db.query(ToolJob).filter(ToolJob.report_id == outcome.report_id).all()
        self.assertTrue(outcome.tool_plan.enqueued)
        self.assertEqual({job.kind for job in jobs}, {"EXCEL_REPORT", "CASE_CREATE", "ALERT_SEND"})
        self.assertEqual(self.db.query(PsychologicalReport).count(), 1)

    def test_report_is_rolled_back_when_outbox_enqueue_fails(self):
        runtime = SimpleNamespace(run=lambda *args: high_risk_run())
        with (
            patch("app.agents.harness.create_agent_runtime", return_value=runtime),
            patch("app.agents.harness.ToolQueueService.enqueue_report", side_effect=RuntimeError("queue unavailable")),
        ):
            with self.assertRaisesRegex(RuntimeError, "queue unavailable"):
                self.harness.run(self.user, ChatRequest(message="我打算伤害别人"))

        self.assertEqual(self.db.query(PsychologicalReport).count(), 0)
        self.assertEqual(self.db.query(ToolJob).count(), 0)


def high_risk_run() -> AgentRunResult:
    assessment = PsychologyAssessment(
        emotion=EmotionLabel.HIGH_RISK,
        emotion_score=4.0,
        risk=RiskLevel.HIGH,
        confidence=0.95,
        summary="检测到明确高风险表达",
    )
    return AgentRunResult(
        intent=IntentType.RISK,
        risk_level=RiskLevel.HIGH,
        assessment=assessment,
        retrieved_knowledge=[],
        response_messages=[],
        steps=[],
        memory_brief="无相关历史记忆。",
    )


if __name__ == "__main__":
    unittest.main()
