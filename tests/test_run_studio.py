import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import SecurityAndCacheHeadersMiddleware
from run_studio import DEFAULT_PLACEHOLDER_SECRET, configure_studio_env


def _load_sync_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "sync-studio-demos.py"
    spec = importlib.util.spec_from_file_location("sync_studio_demos", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class RunStudioLauncherTests(unittest.TestCase):
    def test_defaults_gracefully_degrade_to_mock_bm25_sqlite_and_random_secret(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env: dict[str, str] = {}
            summary = configure_studio_env(env, data_dir=Path(tmpdir))

            self.assertEqual(summary["port"], "7860")
            self.assertEqual(summary["host"], "0.0.0.0")
            self.assertEqual(summary["ai_provider"], "mock")
            self.assertEqual(summary["agent_framework"], "event_driven_multi_agent")
            self.assertEqual(summary["knowledge_vector_enabled"], "false")
            self.assertEqual(summary["demo_quick_login"], "true")
            self.assertTrue(summary["database_url"].startswith("sqlite:///"))
            self.assertNotEqual(env["AUTH_TOKEN_SECRET"], DEFAULT_PLACEHOLDER_SECRET)
            self.assertGreaterEqual(len(env["AUTH_TOKEN_SECRET"]), 32)
            self.assertIn("https://huggingface.co", env["ALLOWED_FRAME_ANCESTORS"])
            self.assertIn("https://modelscope.cn", env["ALLOWED_FRAME_ANCESTORS"])

    def test_openai_key_selects_openai_and_production_disables_demo_quick_login(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "APP_ENVIRONMENT": "production",
                "OPENAI_API_KEY": "sk-test-placeholder",
                "PORT": "8080",
            }
            summary = configure_studio_env(env, data_dir=Path(tmpdir))

            self.assertEqual(summary["port"], "8080")
            self.assertEqual(summary["ai_provider"], "openai")
            self.assertEqual(summary["demo_quick_login"], "false")
            self.assertNotIn("ALLOWED_FRAME_ANCESTORS", env)

    def test_gradio_port_fallback_and_csp_frame_ancestors_policy(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"GRADIO_SERVER_PORT": "7861"}
            summary = configure_studio_env(env, data_dir=Path(tmpdir))
            self.assertEqual(summary["port"], "7861")

        app = FastAPI()
        app.add_middleware(SecurityAndCacheHeadersMiddleware)

        @app.get("/ping")
        def _ping():
            return {"ok": True}

        strict_settings = Settings(_env_file=None, allowed_frame_ancestors="")
        studio_settings = Settings(
            _env_file=None,
            allowed_frame_ancestors="'self' https://huggingface.co https://modelscope.cn bad;inject",
        )

        with patch("app.main.get_settings", return_value=strict_settings), TestClient(app) as client:
            res = client.get("/ping")
            self.assertEqual(res.headers.get("x-frame-options"), "DENY")
            self.assertIn("frame-ancestors 'none'", res.headers.get("content-security-policy", ""))

        with patch("app.main.get_settings", return_value=studio_settings), TestClient(app) as client:
            res = client.get("/ping")
            self.assertIsNone(res.headers.get("x-frame-options"))
            csp = res.headers.get("content-security-policy", "")
            self.assertIn("frame-ancestors 'self' https://huggingface.co https://modelscope.cn", csp)
            self.assertNotIn("bad;inject", csp)

    def test_sync_studio_demos_clean_bundle_removes_stale_files_and_preserves_git(self):
        sync_mod = _load_sync_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "hf-space"
            (dest / ".git").mkdir(parents=True)
            (dest / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (dest / ".gitattributes").write_text("*.png filter=lfs\n", encoding="utf-8")
            (dest / "legacy_demo.py").write_text("# old demo\n", encoding="utf-8")

            summary = sync_mod.sync_bundle(target="hf", dest=dest, clean=True)
            self.assertGreater(summary["copiedFiles"], 20)
            self.assertEqual(summary["removedEntries"], 1)
            self.assertTrue((dest / ".git" / "HEAD").is_file())
            self.assertTrue((dest / ".gitattributes").is_file())
            self.assertFalse((dest / "legacy_demo.py").exists())
            self.assertTrue((dest / "run_studio.py").is_file())
            self.assertTrue((dest / "app" / "main.py").is_file())
            self.assertTrue((dest / "alembic.ini").is_file())
            self.assertTrue((dest / "docs" / "assets" / "student-portal.png").is_file())
            self.assertFalse((dest / "app" / "eval_suite").exists())
            self.assertFalse((dest / "app" / "rag_eval").exists())
            self.assertFalse((dest / "tests").exists())

            dockerfile_text = (dest / "Dockerfile").read_text(encoding="utf-8")
            self.assertIn("ENV STUDIO_MODE=true PORT=7860", dockerfile_text)
            self.assertIn("useradd -M -u 1000 -g 1000", dockerfile_text)

            readme_text = (dest / "README.md").read_text(encoding="utf-8")
            self.assertIn("sdk: docker", readme_text)
            self.assertIn("app_port: 7860", readme_text)
            self.assertIn("CareHarbor", readme_text)

    def test_sync_studio_demos_branch_autodetect_redact_dry_run_and_clean_push(self):
        import io
        import subprocess
        from contextlib import redirect_stdout

        sync_mod = _load_sync_module()

        # Credential redaction in git stderr/stdout
        redacted = sync_mod._redact_text("fatal: unable to access 'https://user:secret_tok@modelscope.cn/foo.git/'")
        self.assertNotIn("secret_tok", redacted)
        self.assertIn("https://***@modelscope.cn/foo.git/", redacted)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bare = tmp / "remote.git"
            dest = tmp / "ms-studio"
            subprocess.run(["git", "init", "--bare", "-b", "master", str(bare)], check=True, capture_output=True)
            subprocess.run(["git", "init", "-b", "master", str(dest)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(dest), "config", "user.name", "Tester"], check=True)
            subprocess.run(["git", "-C", str(dest), "config", "user.email", "tester@example.com"], check=True)
            subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", str(bare)], check=True)

            # Auto-detect destination branch = master
            self.assertEqual(sync_mod.detect_git_branch(dest, target="modelscope"), "master")

            # Dry-run should not write files and should report detected branch
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sync_mod.main(["--target", "modelscope", "--dest", str(dest), "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertIn("branch=master", buf.getvalue())
            self.assertFalse((dest / "run_studio.py").exists())

            # Sync + commit only (not pushed yet)
            sync_mod.sync_bundle(target="modelscope", dest=dest, clean=True)
            res_commit = sync_mod.commit_and_push(
                dest,
                message="test sync",
                push=False,
                remote="origin",
                branch="auto",
                target="modelscope",
            )
            self.assertTrue(res_commit["committed"])
            self.assertFalse(res_commit["pushed"])
            self.assertEqual(res_commit["branch"], "master")

            # Re-run with push=True on already-clean working tree -> still pushes HEAD to master!
            res_push = sync_mod.commit_and_push(
                dest,
                message="test sync",
                push=True,
                remote="origin",
                branch="auto",
                target="modelscope",
            )
            self.assertFalse(res_push["committed"])
            self.assertTrue(res_push["pushed"])
            self.assertEqual(res_push["branch"], "master")
            remote_head = subprocess.run(
                ["git", "--git-dir", str(bare), "rev-parse", "--short", "refs/heads/master"],
                check=True,
                text=True,
                capture_output=True,
            ).stdout.strip()
            self.assertEqual(remote_head, res_push["commit"])

            # Non-git directory returns friendly error guiding --hf-repo or git clone
            non_git = tmp / "plain-dir"
            non_git.mkdir()
            with self.assertRaises(RuntimeError) as ctx:
                sync_mod.commit_and_push(
                    non_git,
                    message="test",
                    push=True,
                    remote="origin",
                    branch="auto",
                    target="hf",
                )
            self.assertIn("--hf-repo", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

