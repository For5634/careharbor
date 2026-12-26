import tempfile
import unittest
from pathlib import Path

from run_studio import DEFAULT_PLACEHOLDER_SECRET, configure_studio_env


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


if __name__ == "__main__":
    unittest.main()
