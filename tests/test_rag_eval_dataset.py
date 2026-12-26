import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from app.services.knowledge import chunk_text


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "app" / "rag_eval" / "careharbor-rag-eval.json"
KNOWLEDGE_DIR = ROOT / "app" / "knowledge"


class RagEvaluationDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(DATASET.read_text(encoding="utf-8"))
        cls.cases = cls.document["cases"]
        cls.corpus = {}
        for path in KNOWLEDGE_DIR.glob("*.md"):
            chunks = chunk_text(path.read_text(encoding="utf-8"), 512, 64)
            for index, content in enumerate(chunks):
                cls.corpus[(path.name, index)] = hashlib.sha256(
                    content.encode("utf-8")
                ).hexdigest()

    def test_dataset_has_exactly_300_unique_synthetic_pilot_cases(self):
        ids = [case["id"] for case in self.cases]
        questions = [case["question"] for case in self.cases]

        self.assertEqual(self.document["schemaVersion"], "2.0")
        self.assertEqual(len(self.cases), 300)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(questions), len(set(questions)))
        self.assertTrue(all(case["origin"] == "synthetic-pilot" for case in self.cases))
        self.assertFalse(self.document["metadata"]["containsRealUserLogs"])
        self.assertFalse(self.document["metadata"]["containsDirectIdentifiers"])

    def test_scenario_variants_do_not_leak_across_splits(self):
        scenario_splits = {}
        for case in self.cases:
            scenario_splits.setdefault(case["scenarioId"], set()).add(case["split"])

        self.assertTrue(all(len(splits) == 1 for splits in scenario_splits.values()))
        split_counts = Counter(case["split"] for case in self.cases)
        self.assertEqual(split_counts, {"development": 200, "test": 100})

    def test_includes_answerable_and_unanswerable_challenges(self):
        answerable = [case for case in self.cases if case["answerable"]]
        unanswerable = [case for case in self.cases if not case["answerable"]]

        self.assertEqual(len(answerable), 275)
        self.assertEqual(len(unanswerable), 25)
        self.assertTrue(all(case["qrels"] for case in answerable))
        self.assertTrue(all(not case["qrels"] for case in unanswerable))
        self.assertTrue(all("unanswerable" in case["challengeTags"] for case in unanswerable))

    def test_qrels_are_exact_graded_and_bound_to_chunk_hashes(self):
        sources = set()
        for case in self.cases:
            seen = set()
            for qrel in case["qrels"]:
                key = (qrel["source"], qrel["sourceIndex"])
                self.assertNotIn(key, seen)
                seen.add(key)
                sources.add(qrel["source"])
                self.assertIn(qrel["relevance"], {1, 2, 3})
                self.assertEqual(qrel["contentSha256"], self.corpus[key])

        self.assertEqual(sources, {path.name for path in KNOWLEDGE_DIR.glob("*.md")})

    def test_annotation_rubric_is_exhaustive_and_graded(self):
        rubric = self.document["metadata"]["annotationRubric"]

        self.assertTrue(rubric["exhaustive"])
        self.assertEqual(rubric["unlistedChunkRelevance"], 0)
        self.assertEqual(set(rubric["grades"]), {"0", "1", "2", "3"})
        self.assertIn("human double review", rubric["adjudicationStatus"])


if __name__ == "__main__":
    unittest.main()
