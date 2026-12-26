import unittest

from app.rag_eval.runner import evaluate_retrieved, summarize
from app.services.knowledge import SearchResult


class RagEvaluationMetricTests(unittest.TestCase):
    def setUp(self):
        self.lookup = {
            10: {"source": "guide.md", "sourceIndex": 0, "contentSha256": "a"},
            11: {"source": "guide.md", "sourceIndex": 1, "contentSha256": "b"},
            12: {"source": "guide.md", "sourceIndex": 2, "contentSha256": "c"},
        }
        self.case = {
            "id": "q1",
            "question": "测试问题",
            "answerable": True,
            "qrels": [
                {"source": "guide.md", "sourceIndex": 0, "relevance": 3},
                {"source": "guide.md", "sourceIndex": 1, "relevance": 1},
            ],
        }

    def test_exact_chunk_identity_replaces_source_level_matching(self):
        result = evaluate_retrieved(
            [SearchResult(12, "guide.md", "same source but wrong chunk", 1.0)],
            self.case,
            1,
            self.lookup,
        )

        self.assertFalse(result["hit"])
        self.assertEqual(result["recallAtK"], 0.0)
        self.assertEqual(result["retrieved"][0]["relevance"], 0)

    def test_recall_counts_all_labeled_chunks_and_ndcg_uses_grades(self):
        result = evaluate_retrieved(
            [
                SearchResult(11, "guide.md", "marginal", 1.0),
                SearchResult(10, "guide.md", "direct", 0.9),
            ],
            self.case,
            1,
            self.lookup,
            cutoffs=(1, 2),
        )

        self.assertEqual(result["metricsByK"]["1"]["recallAtK"], 0.5)
        self.assertEqual(result["metricsByK"]["2"]["recallAtK"], 1.0)
        self.assertLess(result["metricsByK"]["2"]["ndcgAtK"], 1.0)

    def test_unanswerable_cases_are_scored_separately(self):
        case = {
            "id": "q2",
            "question": "知识库外问题",
            "answerable": False,
            "qrels": [],
        }
        result = evaluate_retrieved(
            [SearchResult(10, "guide.md", "forced result", 0.1)],
            case,
            1,
            self.lookup,
        )
        metrics = summarize([result], 1)

        self.assertIsNone(result["recallAtK"])
        self.assertFalse(result["noAnswerCorrect"])
        self.assertEqual(metrics["unanswerableCases"], 1)
        self.assertEqual(metrics["noAnswerAccuracy"], 0.0)
        self.assertEqual(metrics["falsePositiveRate"], 1.0)


if __name__ == "__main__":
    unittest.main()
