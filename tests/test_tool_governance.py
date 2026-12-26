import unittest
from datetime import datetime
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.enums import RiskLevel, ToolJobKind
from app.core.database import Base
from app.models.entities import PsychologicalReport, ToolAuditRecord, ToolJob
from app.services.tool_governance import ToolPolicyRegistry
from app.services.tool_queue import ToolQueueWorker


def report(risk: RiskLevel):
    return SimpleNamespace(risk_level=risk.value)


class ToolGovernanceTests(unittest.TestCase):
    def test_high_risk_alert_is_allowed_only_for_high_risk(self):
        allowed, _, _ = ToolPolicyRegistry.authorize(ToolJobKind.ALERT_SEND.value, report(RiskLevel.HIGH))
        blocked, reason, _ = ToolPolicyRegistry.authorize(ToolJobKind.ALERT_SEND.value, report(RiskLevel.LOW))

        self.assertTrue(allowed)
        self.assertFalse(blocked)
        self.assertIn("不允许", reason)

    def test_medium_case_create_is_allowed_but_low_is_blocked(self):
        allowed, _, _ = ToolPolicyRegistry.authorize(ToolJobKind.CASE_CREATE.value, report(RiskLevel.MEDIUM))
        blocked, _, _ = ToolPolicyRegistry.authorize(ToolJobKind.CASE_CREATE.value, report(RiskLevel.LOW))

        self.assertTrue(allowed)
        self.assertFalse(blocked)

    def test_unknown_tool_is_blocked(self):
        allowed, reason, policy = ToolPolicyRegistry.authorize("DELETE_EVERYTHING", report(RiskLevel.HIGH))

        self.assertFalse(allowed)
        self.assertIsNone(policy)
        self.assertIn("未知工具", reason)

    def test_worker_enforces_governance_before_tool_execution(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        try:
            report_row = PsychologicalReport(
                user_id=1,
                session_id=1,
                content="test",
                intent="RISK",
                emotion="HIGH_RISK",
                emotion_score=4.0,
                risk_level=RiskLevel.HIGH.value,
                confidence=0.95,
                summary="test",
            )
            db.add(report_row)
            db.flush()
            job = ToolJob(
                report_id=report_row.id,
                kind="DELETE_EVERYTHING",
                status="RUNNING",
                attempts=1,
                max_attempts=3,
                run_after=datetime.utcnow(),
            )
            db.add(job)
            db.commit()

            worker = ToolQueueWorker.__new__(ToolQueueWorker)
            worker.settings = SimpleNamespace()
            with self.assertRaisesRegex(RuntimeError, "未知工具"):
                worker._execute(db, job)

            audit = db.query(ToolAuditRecord).one()
            self.assertFalse(audit.allowed)
            self.assertEqual(audit.status, "BLOCKED")
        finally:
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
