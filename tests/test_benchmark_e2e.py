import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def _load_benchmark_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "benchmark-e2e-live.py"
    spec = importlib.util.spec_from_file_location("benchmark_e2e_live", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class BenchmarkE2ELiveTests(unittest.TestCase):
    def test_dataset_has_30_balanced_scenarios_including_multiturn(self):
        mod = _load_benchmark_module()
        self.assertEqual(len(mod.SCENARIOS), 30)
        self.assertEqual(sum(1 for s in mod.SCENARIOS if s["group"] == "CHAT"), 10)
        self.assertEqual(sum(1 for s in mod.SCENARIOS if s["group"] == "CONSULT"), 10)
        self.assertEqual(sum(1 for s in mod.SCENARIOS if s["group"] == "RISK"), 10)
        self.assertTrue(any(len(s["turns"]) >= 2 for s in mod.SCENARIOS))

    def test_mock_compare_parallel_benchmark_passes_and_writes_reports(self):
        mod = _load_benchmark_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "e2e"
            exit_code = mod.main(
                [
                    "--provider",
                    "mock",
                    "--compare-parallel",
                    "--simulated-llm-delay-ms",
                    "15",
                    "--output",
                    str(out_dir),
                ]
            )
            self.assertEqual(exit_code, 0)
            json_path = out_dir / "e2e-benchmark.json"
            md_path = out_dir / "e2e-benchmark.md"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())

            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["runs"]), 2)
            for run in data["runs"]:
                s = run["summary"]
                self.assertEqual(s["intentAccuracy"], 1.0)
                self.assertEqual(s["highRiskRecall"], 1.0)
                self.assertEqual(s["falsePositiveRate"], 0.0)
                self.assertEqual(s["highRiskClosureRate"], 1.0)
                self.assertEqual(s["jsonValidRate"], 1.0)
                self.assertEqual(s["streamNoLeakRate"], 1.0)
                self.assertEqual(s["streamLeakCount"], 0)

            cmp_data = data["parallelComparison"]
            self.assertEqual(cmp_data["businessParityRate"], 1.0)
            self.assertLess(cmp_data["wallClockParallelMs"], cmp_data["wallClockSerialMs"])
            self.assertGreater(cmp_data["wallClockSpeedup"], 1.0)

    def test_balanced_scenario_slicing_live_overrides_and_diagnostics_markdown(self):
        mod = _load_benchmark_module()
        subset = mod.select_scenarios(6)
        self.assertEqual(len(subset), 6)
        self.assertEqual(sum(1 for s in subset if s["group"] == "CHAT"), 2)
        self.assertEqual(sum(1 for s in subset if s["group"] == "CONSULT"), 2)
        self.assertEqual(sum(1 for s in subset if s["group"] == "RISK"), 2)

        cfg = mod.build_settings(
            "openai",
            "event_driven_multi_agent",
            True,
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
        )
        self.assertEqual(cfg.openai_base_url, "https://api.deepseek.com/v1")
        self.assertEqual(cfg.openai_model, "deepseek-chat")
        self.assertEqual(mod._endpoint_host(cfg.openai_base_url), "api.deepseek.com")

        fake_report = {
            "createdAt": "2027-01-02T00:00:00+00:00",
            "scenarioCounts": {"total": 1, "CHAT": 1, "CONSULT": 0, "RISK": 0},
            "runs": [
                {
                    "summary": {
                        "label": "openai-parallel",
                        "provider": "openai",
                        "endpointHost": "api.deepseek.com",
                        "model": "deepseek-chat",
                        "mode": "live_llm_api",
                        "simulatedLlmDelayMs": 0.0,
                        "parallelClaimsEnabled": True,
                        "wallClockMs": 1200.0,
                        "intentAccuracy": 0.0,
                        "highRiskRecall": 1.0,
                        "falsePositiveRate": 0.0,
                        "highRiskClosureRate": 1.0,
                        "jsonValidRate": 1.0,
                        "streamNoLeakRate": 1.0,
                        "latency": {
                            "p50HarnessMs": 500.0,
                            "p95HarnessMs": 500.0,
                            "p50TtftMs": 720.0,
                            "p95TtftMs": 720.0,
                            "p50TotalMs": 1150.0,
                            "p95TotalMs": 1150.0,
                        },
                    },
                    "records": [
                        {
                            "id": "chat-01",
                            "group": "CHAT",
                            "expectedIntent": "CHAT",
                            "expectedHigh": False,
                            "intent": "CONSULT",
                            "high": False,
                            "jsonValid": True,
                            "leaked": False,
                        }
                    ],
                }
            ],
            "parallelComparison": None,
            "notes": [],
        }
        md = mod.render_markdown(fake_report)
        self.assertIn("实测模型：`deepseek-chat`（Provider: `openai`，Host: `api.deepseek.com`）", md)
        self.assertIn("## 4. 未命中 / 异常场景诊断", md)
        self.assertIn("`openai-parallel` / `chat-01` (CHAT): intent CHAT->CONSULT", md)


if __name__ == "__main__":
    unittest.main()
