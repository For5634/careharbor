import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.database import Base
from app.models.entities import KnowledgeChunk
from app.services.knowledge import (
    KnowledgeService,
    SearchResult,
    parse_embedding,
    reciprocal_rank_fusion,
    serialize_embedding,
)
from app.services.vector_store import ChromaKnowledgeStore, VectorStoreUnavailable


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_document_present_in_both_routes_wins_rrf(self):
        vector = [
            SearchResult(1, "vector-only.md", "semantic candidate", 0.99),
            SearchResult(3, "shared.md", "shared candidate", 0.82),
        ]
        bm25 = [
            SearchResult(2, "lexical-only.md", "keyword candidate", 12.4),
            SearchResult(3, "shared.md", "shared candidate", 7.2),
        ]

        fused = reciprocal_rank_fusion([(vector, 0.65), (bm25, 0.35)], rrf_k=60)

        self.assertEqual(fused[0].chunk_id, 3)
        self.assertEqual(fused[0].score, 1.0)
        self.assertGreater(fused[1].score, fused[2].score)

    def test_adaptive_fusion_uses_vectors_only_for_low_bm25_confidence(self):
        service = object.__new__(KnowledgeService)
        service.settings = Settings(
            _env_file=None,
            knowledge_adaptive_fusion_enabled=True,
            knowledge_bm25_confidence_threshold=35.0,
            knowledge_low_confidence_vector_weight=0.35,
        )
        vector = [SearchResult(1, "semantic.md", "semantic", 0.9)]

        low_confidence = [SearchResult(2, "lexical.md", "lexical", 30.0)]
        high_confidence = [SearchResult(2, "lexical.md", "lexical", 40.0)]

        self.assertEqual(service._fusion_weights(vector, low_confidence), (0.35, 0.65))
        self.assertEqual(service._fusion_weights(vector, high_confidence), (0.0, 1.0))

    def test_real_chroma_and_bm25_routes_flow_through_rrf_and_rerank(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = create_engine("sqlite:///:memory:")
            Base.metadata.create_all(engine)
            db = sessionmaker(bind=engine)()
            settings = Settings(
                _env_file=None,
                ai_provider="mock",
                database_url="sqlite:///:memory:",
                knowledge_vector_enabled=True,
                knowledge_vector_required=True,
                embedding_provider="ollama",
                chroma_persist_dir=str(Path(tmp) / "chroma"),
                chroma_snapshot_dir=str(Path(tmp) / "snapshots"),
                chroma_collection_name="careharbor_test_rrf",
                knowledge_candidate_k=2,
                knowledge_top_k=2,
                knowledge_rrf_k=60,
                knowledge_rerank_enabled=True,
            )
            service = None
            try:
                rows = [
                    KnowledgeChunk(
                        source="vector-only.md",
                        source_index=0,
                        content="呼吸练习能够帮助身体逐渐稳定",
                        embedding_json=json.dumps([1.0, 0.0]),
                    ),
                    KnowledgeChunk(
                        source="lexical-only.md",
                        source_index=0,
                        content="考试焦虑 考试焦虑 应对建议",
                        embedding_json=json.dumps([0.0, 1.0]),
                    ),
                    KnowledgeChunk(
                        source="shared.md",
                        source_index=0,
                        content="考试焦虑时可以先做呼吸练习并联系辅导员",
                        embedding_json=json.dumps([0.9, 0.1]),
                    ),
                ]
                db.add_all(rows)
                db.commit()
                service = KnowledgeService(db, settings)
                for row, embedding in zip(rows, [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]):
                    row.embedding_json = serialize_embedding(embedding, service.vector_store.fingerprint)
                db.commit()
                service.vector_store.collection.upsert(
                    ids=[f"knowledge-chunk-{row.id}" for row in rows],
                    documents=[row.content for row in rows],
                    metadatas=[
                        {"db_id": row.id, "source": row.source, "source_index": row.source_index}
                        for row in rows
                    ],
                    embeddings=[[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],
                )
                service.vector_store.embed_query = lambda text: [1.0, 0.0]
                service.vector_store.healthcheck = lambda: ("UP", "test embedding provider")

                with (
                    patch.object(service, "_retrieve_vector", wraps=service._retrieve_vector) as vector_route,
                    patch.object(service, "_retrieve_bm25", wraps=service._retrieve_bm25) as bm25_route,
                    patch.object(service, "_rerank", wraps=service._rerank) as rerank,
                ):
                    results = service.retrieve("考试焦虑", top_k=2)

                self.assertEqual(results[0].source, "shared.md")
                vector_route.assert_called_once()
                bm25_route.assert_called_once()
                rerank.assert_called_once()
                status = service.status()
                self.assertEqual(status["fusionAlgorithm"], "weighted_rrf")
                self.assertEqual(status["rrfK"], 60)
                self.assertTrue(status["vectorAvailable"])
                self.assertEqual(status["embeddingProvider"], "ollama")
                self.assertEqual(status["embeddingModel"], "embeddinggemma:latest")
                self.assertTrue(status["adaptiveFusionEnabled"])
            finally:
                if service is not None:
                    service.vector_store.client._system.stop()
                db.close()
                engine.dispose()
                service = None
                gc.collect()
                from chromadb.api.client import SharedSystemClient

                SharedSystemClient.clear_system_cache()
                gc.collect()


class EmbeddingProviderTests(unittest.TestCase):
    def _store_without_chroma(self, **overrides) -> ChromaKnowledgeStore:
        values = {
            "embedding_provider": "ollama",
            "embedding_batch_size": 2,
            "embedding_max_retries": 0,
        }
        values.update(overrides)
        settings = Settings(_env_file=None, **values)
        store = object.__new__(ChromaKnowledgeStore)
        store.settings = settings
        store.provider = settings.embedding_provider
        store.model = store._model_for_provider()
        store.endpoint = store._base_url_for_provider()
        store.query_strategy = store._query_strategy()
        store.fingerprint = "test-fingerprint"
        store.can_embed = True
        store.error = ""
        store.last_error = ""
        store.last_success_at = None
        return store

    def test_ollama_embeddings_are_batched_and_validated(self):
        store = self._store_without_chroma()
        calls = []

        def fake_post(url, *, headers, json, timeout, trust_env):
            calls.append((url, headers, json, timeout))
            self.assertFalse(trust_env)
            vectors = [[float(index), 1.0] for index, _ in enumerate(json["input"])]
            return httpx.Response(200, json={"embeddings": vectors}, request=httpx.Request("POST", url))

        with patch("app.services.vector_store.httpx.post", side_effect=fake_post):
            embeddings = store.embed_texts(["a", "b", "c"])

        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][0].endswith("/api/embed"))
        self.assertEqual(calls[0][2]["model"], "embeddinggemma:latest")
        self.assertEqual(
            calls[0][2]["input"],
            ["title: none | text: a", "title: none | text: b"],
        )
        self.assertEqual(len(embeddings), 3)
        self.assertIsNotNone(store.last_success_at)

    def test_openai_compatible_embedding_uses_dedicated_api_config(self):
        store = self._store_without_chroma(
            embedding_provider="openai",
            embedding_api_base_url="https://api.siliconflow.cn/v1",
            embedding_api_key="embedding-only-key",
            embedding_api_model="BAAI/bge-m3",
            openai_api_key="chat-key-must-not-be-used",
        )

        def fake_post(url, *, headers, json, timeout, trust_env):
            self.assertEqual(url, "https://api.siliconflow.cn/v1/embeddings")
            self.assertEqual(headers["Authorization"], "Bearer embedding-only-key")
            self.assertEqual(json["model"], "BAAI/bge-m3")
            self.assertTrue(trust_env)
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
                request=httpx.Request("POST", url),
            )

        with patch("app.services.vector_store.httpx.post", side_effect=fake_post):
            embedding = store.embed_query("考试焦虑怎么办")

        self.assertEqual(embedding, [1.0, 0.0])
        self.assertEqual(store.query_strategy, "symmetric-plain-v1")

    def test_external_embedding_redacts_common_identifiers(self):
        store = self._store_without_chroma(
            embedding_provider="openai",
            embedding_api_base_url="https://api.siliconflow.cn/v1",
            embedding_api_key="embedding-only-key",
            embedding_api_model="BAAI/bge-m3",
            embedding_external_redact_pii=True,
        )
        payloads = []

        def fake_post(url, *, headers, json, timeout, trust_env):
            payloads.extend(json["input"])
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
                request=httpx.Request("POST", url),
            )

        with patch("app.services.vector_store.httpx.post", side_effect=fake_post):
            store.embed_query("手机号 13800138000，最近失眠")

        self.assertEqual(payloads, ["手机号 [已脱敏]，最近失眠"])

    def test_invalid_embedding_dimensions_fail_closed(self):
        store = self._store_without_chroma()

        def fake_post(url, *, headers, json, timeout, trust_env):
            return httpx.Response(
                200,
                json={"embeddings": [[1.0, 2.0], [1.0]]},
                request=httpx.Request("POST", url),
            )

        with patch("app.services.vector_store.httpx.post", side_effect=fake_post):
            with self.assertRaises(VectorStoreUnavailable):
                store.embed_texts(["a", "b"])
        self.assertIn("向量维度不一致", store.last_error)

    def test_cached_embedding_requires_matching_model_fingerprint(self):
        raw = serialize_embedding([0.1, 0.2], "provider-model-a")

        self.assertEqual(parse_embedding(raw, "provider-model-a"), [0.1, 0.2])
        self.assertIsNone(parse_embedding(raw, "provider-model-b"))
        self.assertIsNone(parse_embedding("[0.1,0.2]", "provider-model-a"))

    def test_qwen_query_uses_instruction_but_documents_do_not(self):
        store = self._store_without_chroma(ollama_embedding_model="qwen3-embedding:0.6b")
        payloads = []

        def fake_post(url, *, headers, json, timeout, trust_env):
            payloads.append(json["input"])
            return httpx.Response(
                200,
                json={"embeddings": [[1.0, 0.0] for _ in json["input"]]},
                request=httpx.Request("POST", url),
            )

        with patch("app.services.vector_store.httpx.post", side_effect=fake_post):
            store.embed_query("考试焦虑怎么办")
            store.embed_documents(["可以先做呼吸练习"])

        self.assertTrue(payloads[0][0].startswith("Instruct: "))
        self.assertIn("\nQuery:考试焦虑怎么办", payloads[0][0])
        self.assertEqual(payloads[1], ["可以先做呼吸练习"])

    def test_embeddinggemma_uses_asymmetric_retrieval_prefixes(self):
        store = self._store_without_chroma(ollama_embedding_model="embeddinggemma:latest")

        self.assertEqual(
            store._prepare_text("怎么缓解焦虑", "query"),
            "task: search result | query: 怎么缓解焦虑",
        )
        self.assertEqual(
            store._prepare_text("呼吸练习步骤", "document"),
            "title: none | text: 呼吸练习步骤",
        )

    def test_ollama_healthcheck_requires_configured_model(self):
        store = self._store_without_chroma()
        response = httpx.Response(
            200,
            json={"models": [{"name": "another-model:latest"}]},
            request=httpx.Request("GET", "http://localhost:11434/api/tags"),
        )

        with patch("app.services.vector_store.httpx.get", return_value=response):
            health, detail = store.healthcheck()

        self.assertEqual(health, "DOWN")
        self.assertIn("未安装", detail)


if __name__ == "__main__":
    unittest.main()
