import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import router
from app.core.config import Settings
from app.core.database import Base, get_db
from app.core.enums import EmotionLabel, IntentType, RiskCaseStatus, RiskLevel, ToolJobKind, ToolJobStatus
from app.core.security import create_access_token
from app.models.entities import (
    ChatSession,
    DeadLetterRecord,
    PsychologicalReport,
    RiskCase,
    ToolAuditRecord,
    ToolJob,
    UserAccount,
)
from app.services.tools import ToolOrchestrationService


class Phase2AdminApiTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.excel_path = Path(self.tmpdir.name) / "careharbor-risk-ledger.xlsx"
        self.engine = create_engine(
            "sqlite://",
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(self.engine)
        self.factory = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self.settings = Settings(
            _env_file=None,
            app_environment="development",
            demo_quick_login=False,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            tool_queue_enabled=True,
            excel_path=str(self.excel_path),
        )

        self.app = FastAPI()
        self.app.include_router(router)

        def override_db():
            with self.factory() as db:
                yield db

        self.app.dependency_overrides[get_db] = override_db

        with self.factory() as db:
            student = UserAccount(
                username="student",
                display_name="测试学生",
                password_hash="unused",
                roles_csv="ROLE_USER",
            )
            admin = UserAccount(
                username="admin",
                display_name="辅导员管理员",
                password_hash="unused",
                roles_csv="ROLE_ADMIN",
            )
            db.add_all([student, admin])
            db.flush()
            self.student_headers = {"Authorization": f"Bearer {create_access_token(student, self.settings)}"}
            self.admin_headers = {"Authorization": f"Bearer {create_access_token(admin, self.settings)}"}

            session = ChatSession(public_id="sess-p2", user_id=student.id, title="危机倾诉")
            db.add(session)
            db.flush()

            report = PsychologicalReport(
                user_id=student.id,
                session_id=session.id,
                content="我撑不下去了",
                intent=IntentType.RISK.value,
                emotion=EmotionLabel.HIGH_RISK.value,
                emotion_score=4.0,
                risk_level=RiskLevel.HIGH.value,
                confidence=0.95,
                summary="检测到明确高风险表达",
            )
            db.add(report)
            db.flush()
            self.report_id = report.id

            risk_case = RiskCase(
                report_id=report.id,
                risk_level=RiskLevel.HIGH.value,
                status=RiskCaseStatus.OPEN.value,
                owner="counselor@campus.edu",
                summary="高风险个案",
                handoff_summary="建议立即跟进",
            )
            db.add(risk_case)
            db.flush()
            self.case_id = risk_case.id

            dead_job = ToolJob(
                report_id=report.id,
                kind=ToolJobKind.ALERT_SEND.value,
                status=ToolJobStatus.DEAD.value,
                attempts=3,
                max_attempts=3,
                last_error="SMTP timeout",
            )
            db.add(dead_job)
            db.flush()
            self.dead_job_id = dead_job.id

            dlq = DeadLetterRecord(
                job_id=dead_job.id,
                report_id=report.id,
                kind=ToolJobKind.ALERT_SEND.value,
                reason="SMTP timeout",
                payload=json.dumps({"reportId": report.id, "kind": ToolJobKind.ALERT_SEND.value}),
            )
            orphan_dlq = DeadLetterRecord(
                job_id=None,
                report_id=report.id,
                kind=ToolJobKind.EXCEL_REPORT.value,
                reason="orphaned failure",
                payload=json.dumps({"reportId": report.id, "kind": ToolJobKind.EXCEL_REPORT.value}),
            )
            db.add_all([dlq, orphan_dlq])
            db.flush()
            self.dlq_id = dlq.id
            self.orphan_dlq_id = orphan_dlq.id
            db.commit()

    def tearDown(self):
        self.engine.dispose()
        self.tmpdir.cleanup()

    def _client_ctx(self, settings=None):
        active = settings or self.settings
        return (
            patch("app.api.routes.get_settings", return_value=active),
            patch("app.core.security.get_settings", return_value=active),
        )

    def test_config_and_demo_info_probes(self):
        p1, p2 = self._client_ctx()
        with p1, p2, TestClient(self.app) as client:
            cfg = client.get("/config")
            self.assertEqual(cfg.status_code, 200)
            self.assertEqual(cfg.json(), {"status": "ok", "app": "CareHarbor", "version": "0.1.0"})

            disabled = client.get("/api/demo/info")
            self.assertEqual(disabled.status_code, 200)
            self.assertEqual(disabled.json(), {"enabled": False})

        demo_dev = Settings(_env_file=None, app_environment="development", demo_quick_login=True)
        p1, p2 = self._client_ctx(demo_dev)
        with p1, p2, TestClient(self.app) as client:
            enabled = client.get("/api/demo/info")
            self.assertEqual(enabled.status_code, 200)
            body = enabled.json()
            self.assertTrue(body["enabled"])
            self.assertEqual(body["accounts"]["student"]["username"], "student")
            self.assertEqual(body["accounts"]["admin"]["username"], "admin")

        demo_prod = Settings(_env_file=None, app_environment="production", demo_quick_login=True)
        p1, p2 = self._client_ctx(demo_prod)
        with p1, p2, TestClient(self.app) as client:
            blocked = client.get("/api/demo/info")
            self.assertEqual(blocked.status_code, 200)
            self.assertEqual(blocked.json(), {"enabled": False})

    def test_admin_endpoints_reject_student_and_unauthenticated(self):
        p1, p2 = self._client_ctx()
        with p1, p2, TestClient(self.app) as client:
            self.assertEqual(client.post(f"/api/admin/cases/{self.case_id}/ack", headers=self.student_headers).status_code, 403)
            self.assertEqual(
                client.post(f"/api/admin/cases/{self.case_id}/notes", headers=self.student_headers, json={"note": "hi"}).status_code,
                403,
            )
            self.assertEqual(
                client.post(f"/api/admin/dead-letters/{self.dlq_id}/retry", headers=self.student_headers).status_code,
                403,
            )
            self.assertEqual(client.get("/api/admin/excel/download", headers=self.student_headers).status_code, 403)
            self.assertEqual(client.post(f"/api/admin/cases/{self.case_id}/ack").status_code, 401)

    def test_case_ack_and_notes_workflow(self):
        p1, p2 = self._client_ctx()
        with p1, p2, TestClient(self.app) as client:
            missing_ack = client.post("/api/admin/cases/99999/ack", headers=self.admin_headers, json={"note": "test"})
            self.assertEqual(missing_ack.status_code, 404)

            ack_res = client.post(
                f"/api/admin/cases/{self.case_id}/ack",
                headers=self.admin_headers,
                json={"note": "已电话联系并安排值班辅导员面谈"},
            )
            self.assertEqual(ack_res.status_code, 200)
            ack_data = ack_res.json()
            self.assertEqual(ack_data["status"], RiskCaseStatus.ACKNOWLEDGED.value)
            self.assertEqual(ack_data["acknowledgedBy"], "admin")
            self.assertIsNotNone(ack_data["acknowledgedAt"])

            blank_note = client.post(
                f"/api/admin/cases/{self.case_id}/notes",
                headers=self.admin_headers,
                json={"note": "   "},
            )
            self.assertEqual(blank_note.status_code, 422)

            missing_note = client.post(
                "/api/admin/cases/99999/notes",
                headers=self.admin_headers,
                json={"note": "跟进"},
            )
            self.assertEqual(missing_note.status_code, 404)

            note_res = client.post(
                f"/api/admin/cases/{self.case_id}/notes",
                headers=self.admin_headers,
                json={"note": "二次回访状态平稳"},
            )
            self.assertEqual(note_res.status_code, 200)
            note_data = note_res.json()
            self.assertEqual(note_data["actor"], "admin")
            self.assertEqual(note_data["note"], "二次回访状态平稳")

            notes_list = client.get(f"/api/admin/cases/{self.case_id}/notes", headers=self.admin_headers).json()
            self.assertEqual(len(notes_list), 2)
            self.assertEqual(notes_list[0]["note"], "已电话联系并安排值班辅导员面谈")
            self.assertEqual(notes_list[1]["note"], "二次回访状态平稳")

    def test_dead_letter_retry_resets_existing_job_and_creates_audit(self):
        p1, p2 = self._client_ctx()
        with p1, p2, TestClient(self.app) as client:
            not_found = client.post("/api/admin/dead-letters/99999/retry", headers=self.admin_headers)
            self.assertEqual(not_found.status_code, 404)

            retried = client.post(f"/api/admin/dead-letters/{self.dlq_id}/retry", headers=self.admin_headers)
            self.assertEqual(retried.status_code, 200)
            job = retried.json()
            self.assertEqual(job["id"], self.dead_job_id)
            self.assertEqual(job["status"], ToolJobStatus.PENDING.value)
            self.assertEqual(job["attempts"], 0)
            self.assertEqual(job["lastError"], "")

            orphan_retried = client.post(f"/api/admin/dead-letters/{self.orphan_dlq_id}/retry", headers=self.admin_headers)
            self.assertEqual(orphan_retried.status_code, 200)
            orphan_job = orphan_retried.json()
            self.assertEqual(orphan_job["status"], ToolJobStatus.PENDING.value)
            self.assertEqual(orphan_job["kind"], ToolJobKind.EXCEL_REPORT.value)

        with self.factory() as db:
            audits = db.query(ToolAuditRecord).filter(ToolAuditRecord.policy == "dlq_manual_retry").all()
            self.assertEqual(len(audits), 2)
            self.assertTrue(all(a.allowed and a.status == "REQUEUED" for a in audits))

    def test_excel_download_404_then_200_after_generation(self):
        p1, p2 = self._client_ctx()
        with p1, p2, TestClient(self.app) as client:
            missing = client.get("/api/admin/excel/download", headers=self.admin_headers)
            self.assertEqual(missing.status_code, 404)

            with self.factory() as db:
                report = db.get(PsychologicalReport, self.report_id)
                ToolOrchestrationService(db, self.settings).write_excel(report)

            downloaded = client.get("/api/admin/excel/download", headers=self.admin_headers)
            self.assertEqual(downloaded.status_code, 200)
            self.assertIn("spreadsheetml", downloaded.headers.get("content-type", ""))
            # Valid XLSX zip header starts with PK
            self.assertTrue(downloaded.content.startswith(b"PK"))

    def test_static_admin_and_index_assets_contain_phase2_structure(self):
        static_dir = Path(__file__).resolve().parents[1] / "app" / "static"
        admin_html = (static_dir / "admin.html").read_text(encoding="utf-8")
        index_html = (static_dir / "index.html").read_text(encoding="utf-8")
        for tab in ('data-tab="cases"', 'data-tab="traces"', 'data-tab="tools"', 'data-tab="knowledge"'):
            self.assertIn(tab, admin_html)
        self.assertIn('id="downloadExcel"', admin_html)
        self.assertIn('id="demoQuickLogin"', index_html)
        self.assertIn("一键体验学生端", index_html)
        self.assertIn("一键体验管理员端", index_html)


if __name__ == "__main__":
    unittest.main()
