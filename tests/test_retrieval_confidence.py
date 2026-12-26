import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.config import Settings
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.retrieval_confidence import (
    ConfidenceCalibration,
    FEATURE_NAMES,
    extract_confidence_features,
)


class RetrievalConfidenceTests(unittest.TestCase):
    def test_missing_exact_local_fact_is_hard_rejected(self):
        features = extract_confidence_features(
            "请告诉我本校心理中心今晚值班老师的姓名和手机号",
            [SearchResult(1, "guide.md", "建议联系心理中心", 0.9)],
            [SearchResult(1, "guide.md", "建议联系心理中心", 20.0)],
            [SearchResult(1, "guide.md", "建议联系心理中心", 0.8)],
        )
        calibration = ConfidenceCalibration(
            feature_names=FEATURE_NAMES,
            means=tuple(0.0 for _ in FEATURE_NAMES),
            scales=tuple(1.0 for _ in FEATURE_NAMES),
            coefficients=tuple(10.0 for _ in FEATURE_NAMES),
            intercept=10.0,
            threshold=0.5,
            embedding_fingerprint="test",
            corpus_fingerprint="test",
            refusal_message="当前知识库没有可靠答案。",
        )

        self.assertEqual(features["unsupportedExactLocalFact"], 1.0)
        self.assertEqual(calibration.predict(features), 0.0)

    def test_low_calibrated_confidence_returns_no_chunks(self):
        service = object.__new__(KnowledgeService)
        service.settings = Settings(
            _env_file=None,
            knowledge_confidence_enabled=True,
            knowledge_confidence_fail_closed=True,
        )
        service.db = MagicMock()
        service.db.query.return_value.all.return_value = []
        service.vector_store = SimpleNamespace(can_embed=True)
        service.last_decision = None
        service._confidence_calibration = None
        service._confidence_error = ""
        calibration = SimpleNamespace(
            predict=lambda features: 0.2,
            threshold=0.6,
            refusal_message="当前知识库没有可靠答案。",
        )
        vector = [SearchResult(1, "guide.md", "generic result", 0.7)]
        bm25 = [SearchResult(1, "guide.md", "generic result", 3.0)]
        ranked = [SearchResult(1, "guide.md", "generic result", 0.6)]

        with (
            patch.object(service, "_retrieve_vector", return_value=vector),
            patch.object(service, "_retrieve_bm25", return_value=bm25),
            patch.object(service, "_fuse_and_rerank", return_value=ranked),
            patch.object(service, "_load_confidence_calibration", return_value=calibration),
        ):
            decision = service.retrieve_with_confidence("无法确认的问题", top_k=4)

        self.assertFalse(decision.accepted)
        self.assertEqual(decision.results, [])
        self.assertEqual(decision.reason, "below_confidence_threshold")
        self.assertEqual(decision.message, "当前知识库没有可靠答案。")

    def test_missing_calibration_fails_closed(self):
        service = object.__new__(KnowledgeService)
        service.settings = Settings(
            _env_file=None,
            knowledge_confidence_enabled=True,
            knowledge_confidence_fail_closed=True,
        )
        service.db = MagicMock()
        service.db.query.return_value.all.return_value = []
        service.vector_store = SimpleNamespace(can_embed=True)
        service.last_decision = None
        service._confidence_calibration = None
        service._confidence_error = "missing"
        ranked = [SearchResult(1, "guide.md", "generic result", 0.6)]

        with (
            patch.object(service, "_retrieve_vector", return_value=[]),
            patch.object(service, "_retrieve_bm25", return_value=ranked),
            patch.object(service, "_fuse_and_rerank", return_value=ranked),
            patch.object(service, "_load_confidence_calibration", return_value=None),
        ):
            decision = service.retrieve_with_confidence("普通问题", top_k=4)

        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "calibration_unavailable")


if __name__ == "__main__":
    unittest.main()
