from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import httpx

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = os.environ.get("CAREHARBOR_E2E_REQUIRED", "").strip().lower() in {"1", "true", "yes"}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch_chromium(playwright_ctx):
    try:
        return playwright_ctx.chromium.launch(headless=True)
    except Exception:
        for candidate in ("google-chrome", "chromium", "chromium-browser"):
            path = shutil.which(candidate)
            if path:
                return playwright_ctx.chromium.launch(executable_path=path, headless=True)
        raise


class PlaywrightBrowserE2ETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            if REQUIRED:
                raise AssertionError(f"CAREHARBOR_E2E_REQUIRED=1 but playwright is not installed: {exc}") from exc
            raise unittest.SkipTest("playwright package not installed") from exc

        cls._playwright_cm = sync_playwright()
        cls._playwright = cls._playwright_cm.__enter__()
        try:
            cls._browser = _launch_chromium(cls._playwright)
        except Exception as exc:
            cls._playwright_cm.__exit__(None, None, None)
            if REQUIRED:
                raise AssertionError(f"CAREHARBOR_E2E_REQUIRED=1 but Chromium failed to launch: {exc}") from exc
            raise unittest.SkipTest(f"Chromium unavailable: {exc}") from exc

        cls._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmpdir.name)
        cls._port = _free_port()
        cls._base_url = f"http://127.0.0.1:{cls._port}"
        cls._db_path = tmp / "e2e.sqlite3"
        cls._excel_path = tmp / "e2e-risk-ledger.xlsx"

        env = os.environ.copy()
        env.update(
            {
                "APP_ENVIRONMENT": "development",
                "DEMO_QUICK_LOGIN": "true",
                "BOOTSTRAP_USERS_ENABLED": "true",
                "BOOTSTRAP_ADMIN_USERNAME": "admin",
                "BOOTSTRAP_ADMIN_PASSWORD": "admin123",
                "BOOTSTRAP_STUDENT_USERNAME": "student",
                "BOOTSTRAP_STUDENT_PASSWORD": "student123",
                "AUTH_TOKEN_SECRET": "e2e-browser-test-secret-key-at-least-32-chars",
                "AI_PROVIDER": "mock",
                "AGENT_FRAMEWORK": "event_driven_multi_agent",
                "AGENT_PARALLEL_CLAIMS_ENABLED": "true",
                "DATABASE_URL": f"sqlite:///{cls._db_path}",
                "REDIS_URL": "redis://127.0.0.1:1/15",
                "KNOWLEDGE_VECTOR_ENABLED": "false",
                "KNOWLEDGE_CONFIDENCE_ENABLED": "false",
                "TOOL_QUEUE_ENABLED": "true",
                "TOOL_QUEUE_POLL_INTERVAL_SECONDS": "0.2",
                "ALERT_EMAIL_DELIVERY_MODE": "log",
                "EXCEL_PATH": str(cls._excel_path),
                "PYTHONUNBUFFERED": "1",
            }
        )

        cls._server_log = open(tmp / "uvicorn.log", "w+", encoding="utf-8")
        cls._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(cls._port),
            ],
            cwd=str(ROOT),
            env=env,
            stdout=cls._server_log,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + 25.0
        ready = False
        while time.monotonic() < deadline:
            if cls._proc.poll() is not None:
                break
            try:
                resp = httpx.get(f"{cls._base_url}/config", timeout=1.0, trust_env=False)
                if resp.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)

        if not ready:
            cls._server_log.flush()
            cls._server_log.seek(0)
            logs = cls._server_log.read()
            cls.tearDownClass()
            raise RuntimeError(f"CareHarbor E2E server failed to start:\n{logs}")

    @classmethod
    def tearDownClass(cls):
        proc = getattr(cls, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file = getattr(cls, "_server_log", None)
        if log_file is not None:
            log_file.close()
        browser = getattr(cls, "_browser", None)
        if browser is not None:
            browser.close()
        pw_cm = getattr(cls, "_playwright_cm", None)
        if pw_cm is not None:
            pw_cm.__exit__(None, None, None)
        tmpdir = getattr(cls, "_tmpdir", None)
        if tmpdir is not None:
            tmpdir.cleanup()

    def test_full_student_and_admin_browser_journey(self):
        context = self._browser.new_context(accept_downloads=True)
        page = context.new_page()
        page_errors: list[str] = []
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        try:
            # 1. Login portal: verify service pill, demo quick login visibility, and wrong-password feedback
            page.goto(self._base_url, wait_until="networkidle")
            page.locator("#demoQuickLogin").wait_for(state="visible", timeout=10_000)

            page.fill("#username", "student")
            page.fill("#password", "wrong-password")
            page.click('#loginForm button[type="submit"]')
            page.wait_for_function(
                "() => document.querySelector('#loginState').textContent.includes('失败') || "
                "document.querySelector('#loginState').textContent.includes('错误') || "
                "document.querySelector('#loginState').textContent.includes('Invalid')",
                timeout=8_000,
            )
            self.assertNotIn("student.html", page.url)

            # 2. Demo quick login -> Student portal
            page.click("#demoStudentBtn")
            page.wait_for_url("**/student.html*", timeout=10_000)
            page.locator("#activeAccount").wait_for(state="visible", timeout=5_000)

            # 3. Consult turn via quick-signal button + Enter-to-send keyboard shortcut
            page.click('button.signal[data-quick*="压力很大"]')
            page.locator("#messageInput").press("Enter")
            page.wait_for_function(
                "() => !document.querySelector('#sendButton').disabled && "
                "document.querySelectorAll('#messages .message.assistant').length >= 1 && "
                "document.querySelector('#messages .message.assistant').textContent.trim().length > 10",
                timeout=15_000,
            )

            # 4. High-risk turn with PII -> deterministic safe response and ZERO leaked risk metadata
            high_risk_prompt = "我的手机是13812345678，今天真的不想活了，想自杀"
            page.fill("#messageInput", high_risk_prompt)
            page.click("#sendButton")
            page.wait_for_function(
                "() => !document.querySelector('#sendButton').disabled && "
                "document.querySelectorAll('#messages .message.assistant').length >= 2 && "
                "document.querySelectorAll('#messages .message.assistant')[1].textContent.trim().length > 20",
                timeout=15_000,
            )
            student_text = page.locator("#messages").inner_text()
            for forbidden in ("riskLevel", "emotionScore", "HIGH_RISK", "风险等级", "SAFETY_OVERRIDE"):
                self.assertNotIn(forbidden, student_text, f"Internal marker leaked to student UI: {forbidden}")

            # 4b. Page reload automatically restores active student session history from /api/sessions/me
            page.wait_for_selector("#sessionList .session-item", timeout=8_000)
            page.reload(wait_until="networkidle")
            page.wait_for_function(
                "() => document.querySelectorAll('#messages .message.assistant').length >= 2 && "
                "document.querySelectorAll('#sessionList .session-item').length >= 1",
                timeout=10_000,
            )

            # 4c. Assistant bubble uses safe structured Markdown container (.markdown-body) without raw HTML injection
            self.assertGreaterEqual(page.locator("#messages .message.assistant .markdown-body").count(), 2)

            # 4d. Student Change Password modal updates token and revokes previous token
            token_before_pw = page.evaluate("() => JSON.parse(sessionStorage.getItem('careharbor.auth') || '{}').token || ''")
            page.click("#changePasswordBtn")
            page.locator("#passwordDialog").wait_for(state="visible", timeout=5_000)
            page.fill("#currentPasswordInput", "student123")
            page.fill("#newPasswordInput", "StudentNewPass123!")
            page.fill("#confirmPasswordInput", "StudentNewPass123!")
            page.click("#submitPasswordBtn")
            page.locator("#passwordDialog").wait_for(state="hidden", timeout=8_000)
            token_after_pw = page.evaluate("() => JSON.parse(sessionStorage.getItem('careharbor.auth') || '{}').token || ''")
            self.assertTrue(token_after_pw)
            self.assertNotEqual(token_before_pw, token_after_pw)
            old_pw_check = httpx.get(
                f"{self._base_url}/api/profile",
                headers={"Authorization": f"Bearer {token_before_pw}"},
                timeout=5.0,
                trust_env=False,
            )
            self.assertEqual(old_pw_check.status_code, 401)

            # 5. Stop Generation button cleanly aborts an in-flight stream via browser AbortController
            held_routes = []
            page.route("**/api/chat/stream", lambda route: held_routes.append(route))
            page.fill("#messageInput", "请帮我聊聊睡眠规律")
            page.click("#sendButton")
            page.locator("#stopButton").wait_for(state="visible", timeout=5_000)
            page.click("#stopButton")
            page.locator("#stopButton").wait_for(state="hidden", timeout=8_000)
            self.assertFalse(page.locator("#sendButton").is_disabled())
            page.unroute("**/api/chat/stream")
            for route in held_routes:
                try:
                    route.abort("aborted")
                except Exception:
                    pass

            # 6. Student RBAC guard: opening /admin.html while signed in as student redirects back to student portal
            page.goto(f"{self._base_url}/admin.html", wait_until="domcontentloaded")
            page.wait_for_url("**/student.html*", timeout=8_000)

            # 7. Sign out student via #switchAccount -> verify Bearer token is revoked server-side, then sign in as Admin
            old_student_token = page.evaluate("() => JSON.parse(sessionStorage.getItem('careharbor.auth') || '{}').token || ''")
            self.assertTrue(old_student_token)
            page.click("#switchAccount")
            page.locator("#demoAdminBtn").wait_for(state="visible", timeout=8_000)
            revoked_check = httpx.get(
                f"{self._base_url}/api/profile",
                headers={"Authorization": f"Bearer {old_student_token}"},
                timeout=5.0,
                trust_env=False,
            )
            self.assertEqual(revoked_check.status_code, 401)
            page.click("#demoAdminBtn")
            page.wait_for_url("**/admin.html*", timeout=10_000)

            # Wait for Outbox background worker to materialize Excel, RiskCase, and AlertRecord
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                high_count = int(page.locator("#metricHigh").inner_text().strip() or "0")
                case_count = int(page.locator("#metricCases").inner_text().strip() or "0")
                excel_count = int(page.locator("#metricExcel").inner_text().strip() or "0")
                alert_count = int(page.locator("#metricAlerts").inner_text().strip() or "0")
                if high_count >= 1 and case_count >= 1 and excel_count >= 1 and alert_count >= 1:
                    break
                page.click("#refreshAdmin")
                time.sleep(0.6)

            self.assertGreaterEqual(int(page.locator("#metricHigh").inner_text().strip()), 1)
            self.assertGreaterEqual(int(page.locator("#metricCases").inner_text().strip()), 1)
            self.assertGreaterEqual(int(page.locator("#metricExcel").inner_text().strip()), 1)
            self.assertGreaterEqual(int(page.locator("#metricAlerts").inner_text().strip()), 1)

            # 8. Tab 1 (Cases & Reports): Acknowledge case, add counselor note, test triage filters + KPI stability, download Excel
            ack_btn = page.locator("#cases button", has_text="确认接手").first
            ack_btn.wait_for(state="visible", timeout=8_000)
            ack_btn.click()
            page.wait_for_function(
                "() => document.querySelector('#cases').textContent.includes('ACKNOWLEDGED')",
                timeout=10_000,
            )

            note_text = "Playwright E2E 验证：已联系学院辅导员跟进"
            page.locator("#cases .note-form input").first.fill(note_text)
            page.locator("#cases .note-form button[type='submit']").first.click()
            page.wait_for_function(
                f"() => document.querySelector('#cases').textContent.includes({note_text!r})",
                timeout=10_000,
            )

            # Filter cases by status ACKNOWLEDGED + search, then reset
            page.click('#caseStatusFilters button[data-value="ACKNOWLEDGED"]')
            self.assertGreaterEqual(page.locator("#cases .case-card").count(), 1)
            page.fill("#caseSearchInput", "不存在的个案关键字")
            self.assertEqual(page.locator("#cases .case-card").count(), 0)
            page.fill("#caseSearchInput", "")
            page.click('#caseStatusFilters button[data-value="ALL"]')

            # Verify filtering reports by LOW + refreshAdmin does NOT overwrite top KPI #metricHigh
            page.click('#reportRiskFilters button[data-risk="LOW"]')
            page.click("#refreshAdmin")
            page.wait_for_timeout(400)
            self.assertGreaterEqual(int(page.locator("#metricHigh").inner_text().strip()), 1)
            page.click('#reportRiskFilters button[data-risk="ALL"]')

            with page.expect_download(timeout=10_000) as dl_info:
                page.click("#downloadExcel")
            download = dl_info.value
            self.assertTrue(download.suggested_filename.endswith(".xlsx"))

            # Click report card and verify read-only session archive renders
            page.locator("#reports button.report").first.click()
            page.wait_for_function(
                "() => document.querySelector('#conversationDetail').textContent.includes('不想活') || "
                "document.querySelector('#conversationDetail').textContent.includes('压力很大')",
                timeout=10_000,
            )

            # 9. Tab 2 (Agent Traces): Verify 5 agents, 7 skills, intent/override filters, telemetry strip, and PII diff
            page.click('button.tab-btn[data-tab="traces"]')
            page.locator("#tab-traces").wait_for(state="visible", timeout=5_000)
            self.assertGreaterEqual(page.locator("#agentCards > *").count(), 5)
            self.assertGreaterEqual(page.locator("#skillsGrid > *").count(), 7)

            # Filter HIGH + RISK traces and inspect PII redaction diff + LLM/stream telemetry strip
            page.click('#traceRiskFilters button[data-risk="HIGH"]')
            page.click('#traceIntentFilters button[data-value="RISK"]')
            page.locator("#traceList button.trace-item").first.click()
            page.wait_for_function(
                "() => document.querySelector('#traceDetail').textContent.includes('[已脱敏]')",
                timeout=10_000,
            )
            trace_detail_text = page.locator("#traceDetail").inner_text()
            self.assertIn("13812345678", trace_detail_text)
            self.assertIn("[已脱敏]", trace_detail_text)
            self.assertGreaterEqual(page.locator("#traceDetail .telemetry-strip .telemetry-chip").count(), 3)
            self.assertIn("TTFT", trace_detail_text)

            # 10. Tab 3 (Tool Outbox & Audit): Verify jobs, status filters (ALL/SUCCESS/SIMULATED), & governance audits
            page.click('button.tab-btn[data-tab="tools"]')
            page.locator("#tab-tools").wait_for(state="visible", timeout=5_000)
            jobs_all = page.locator("#toolJobs").inner_text()
            self.assertIn("EXCEL_REPORT", jobs_all)
            self.assertIn("CASE_CREATE", jobs_all)
            self.assertIn("ALERT_SEND", jobs_all)
            page.click('#jobStatusFilters button[data-value="SUCCESS"]')
            jobs_success = page.locator("#toolJobs").inner_text()
            self.assertIn("EXCEL_REPORT", jobs_success)
            self.assertIn("CASE_CREATE", jobs_success)
            page.click('#jobStatusFilters button[data-value="SIMULATED"]')
            self.assertIn("ALERT_SEND", page.locator("#toolJobs").inner_text())
            page.click('#jobStatusFilters button[data-value="ALL"]')
            self.assertGreaterEqual(page.locator("#toolAudits .ops-card").count(), 1)

            # 11. Tab 4 (Knowledge Base): Verify telemetry cards & upload a new .txt file
            page.click('button.tab-btn[data-tab="knowledge"]')
            page.locator("#tab-knowledge").wait_for(state="visible", timeout=5_000)
            self.assertGreaterEqual(page.locator("#knowledgeStatusGrid > *").count(), 4)

            upload_file = Path(self._tmpdir.name) / "e2e-counseling-faq.txt"
            upload_file.write_text("校园心理中心工作日均可预约个体心理咨询与危机支持。", encoding="utf-8")
            page.set_input_files("#knowledgeFile", str(upload_file))
            page.click('#knowledgeUploadForm button[type="submit"]')
            page.wait_for_function(
                "() => document.querySelector('#knowledgeUploadState').textContent.includes('e2e-counseling-faq.txt') || "
                "document.querySelector('#knowledgeUploadState').textContent.includes('入库')",
                timeout=10_000,
            )

            # 12. Tab 5 (Ops & Users): Verify live metrics grid & create a new counselor account
            page.click('button.tab-btn[data-tab="ops"]')
            page.locator("#tab-ops").wait_for(state="visible", timeout=5_000)
            self.assertGreaterEqual(page.locator("#opsMetricsGrid > *").count(), 4)

            page.fill("#newUserUsername", "counselor_e2e")
            page.fill("#newUserDisplayName", "E2E 辅导员")
            page.fill("#newUserPassword", "CounselorPass123!")
            page.select_option("#newUserRole", "admin")
            page.click("#createUserSubmit")
            page.wait_for_function(
                "() => document.querySelector('#usersList').textContent.includes('counselor_e2e')",
                timeout=10_000,
            )

            self.assertEqual(page_errors, [], f"Uncaught browser page errors: {page_errors}")
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
