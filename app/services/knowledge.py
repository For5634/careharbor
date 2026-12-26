from __future__ import annotations

import json
import hashlib
import logging
import math
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Hashable

from pypdf import PdfReader
from sqlalchemy.orm import Session, load_only, sessionmaker

from app.chunking import chunk_text
from app.core.config import Settings
from app.models.entities import KnowledgeChunk
from app.services.vector_store import (
    FALLBACK_RETRIEVAL_LABEL,
    PRIMARY_RETRIEVAL_LABEL,
    ChromaKnowledgeStore,
    get_cached_vector_store,
)


logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    chunk_id: int | None
    source: str
    content: str
    score: float


@dataclass
class RetrievalCandidate:
    result: SearchResult
    rrf_score: float = 0.0


@dataclass
class RetrievalDecision:
    results: list[SearchResult]
    accepted: bool
    confidence: float | None
    threshold: float | None
    reason: str
    features: dict[str, float]
    message: str = ""


@dataclass(frozen=True)
class _BM25Index:
    signature: str
    documents: tuple[tuple[int, str, str, dict[str, int], int], ...]
    doc_freqs: dict[str, int]
    average_length: float


class _KnowledgeRuntimeState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.last_decision: RetrievalDecision | None = None
        self.confidence_calibration: Any = None
        self.confidence_calibration_key: tuple[str, str, str] | None = None
        self.confidence_error: str = ""
        self.bm25_index: _BM25Index | None = None
        self.corpus_fp_signature: str | None = None
        self.corpus_fp_value: str | None = None
        self.vector_synced_signature: str | None = None


_KNOWLEDGE_STATES_LOCK = threading.Lock()
_KNOWLEDGE_STATES: dict[tuple[Any, ...], _KnowledgeRuntimeState] = {}


def clear_knowledge_runtime_cache() -> None:
    with _KNOWLEDGE_STATES_LOCK:
        _KNOWLEDGE_STATES.clear()


def _get_knowledge_state(db: Session, settings: Settings, fingerprint: str) -> _KnowledgeRuntimeState:
    try:
        bind_key = id(db.get_bind())
    except Exception:
        bind_key = id(db)
    key = (
        bind_key,
        fingerprint,
        str(settings.chroma_persist_dir),
        str(settings.chroma_collection_name),
        str(settings.knowledge_confidence_calibration_path),
    )
    with _KNOWLEDGE_STATES_LOCK:
        state = _KNOWLEDGE_STATES.get(key)
        if state is None:
            state = _KnowledgeRuntimeState()
            _KNOWLEDGE_STATES[key] = state
        return state


@lru_cache(maxsize=8)
def _curated_passages(size, overlap):
    # Match exact shipped content. A same-name upload must not affect this decision.
    root = Path(__file__).resolve().parents[1] / "knowledge"
    return frozenset((path.name, text) for path in root.glob("*.md")
                     for text in chunk_text(path.read_text(encoding="utf8"), size, overlap))


class KnowledgeService:
    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.vector_store = get_cached_vector_store(settings)
        self._state = _get_knowledge_state(db, settings, self.vector_store.fingerprint)
        self.last_decision: RetrievalDecision | None = self._state.last_decision
        self._confidence_calibration = self._state.confidence_calibration
        self._confidence_error = self._state.confidence_error

    def _shared_state(self) -> _KnowledgeRuntimeState | None:
        return getattr(self, "_state", None)

    def _record_decision(self, decision: RetrievalDecision) -> RetrievalDecision:
        self.last_decision = decision
        state = self._shared_state()
        if state is not None:
            state.last_decision = decision
        return decision

    def count(self) -> int:
        return self.db.query(KnowledgeChunk).count()

    def ensure_source(self, source: str, content: str) -> int:
        chunks = chunk_text(content, self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap)
        existing = [
            chunk.content
            for chunk in self.db.query(KnowledgeChunk)
            .options(load_only(KnowledgeChunk.content, KnowledgeChunk.source_index))
            .filter(KnowledgeChunk.source == source)
            .order_by(KnowledgeChunk.source_index.asc())
            .all()
        ]
        if existing == chunks:
            return len(existing)
        return self.ingest(source, content, take_snapshot=False)

    def status(self) -> dict:
        if self.settings.knowledge_confidence_enabled and self._confidence_calibration is None:
            self._load_confidence_calibration()
        state = self._shared_state()
        last_decision = self.last_decision or (state.last_decision if state is not None else None)
        calibration = self._confidence_calibration or (state.confidence_calibration if state is not None else None)
        confidence_error = self._confidence_error or (state.confidence_error if state is not None else "")
        vector_chunks = None
        vector_error = getattr(self.vector_store, "error", "")
        embedding_health, embedding_health_detail = self.vector_store.healthcheck()
        if self.vector_store.can_embed:
            try:
                vector_chunks = self.vector_store.count()
            except Exception as exc:
                vector_error = f"{type(exc).__name__}: {exc}"
        return {
            "retrievalOrder": [
                PRIMARY_RETRIEVAL_LABEL,
                f"{FALLBACK_RETRIEVAL_LABEL} when chromadb/embedding call is unavailable",
            ],
            "primaryRetrieval": PRIMARY_RETRIEVAL_LABEL,
            "fallbackRetrieval": FALLBACK_RETRIEVAL_LABEL,
            "databaseChunks": self.count(),
            "vectorEnabled": self.settings.knowledge_vector_enabled,
            "vectorAvailable": self.vector_store.can_embed and embedding_health != "DOWN",
            "vectorConfigured": self.vector_store.can_embed,
            "vectorRequired": self.settings.knowledge_vector_required,
            "embeddingProvider": self.vector_store.provider,
            "embeddingModel": self.vector_store.model,
            "embeddingEndpoint": self.vector_store.endpoint,
            "embeddingExternalRedactPii": self.settings.embedding_external_redact_pii,
            "embeddingFingerprint": self.vector_store.fingerprint,
            "embeddingQueryStrategy": self.vector_store.query_strategy,
            "embeddingLastSuccessAt": self.vector_store.last_success_at,
            "embeddingLastError": self.vector_store.last_error,
            "embeddingHealth": embedding_health,
            "embeddingHealthDetail": embedding_health_detail,
            "embeddingBatchSize": self.settings.embedding_batch_size,
            "vectorChunks": vector_chunks,
            "chromaSearchEf": self.settings.chroma_search_ef,
            "chromaPersistDir": self.settings.chroma_persist_dir,
            "chromaCollectionName": getattr(
                self.vector_store,
                "collection_name",
                self.settings.chroma_collection_name,
            ),
            "chromaSnapshotDir": self.settings.chroma_snapshot_dir,
            "candidateK": self.settings.knowledge_candidate_k,
            "fusionAlgorithm": "weighted_rrf",
            "topicRerankEnabled": self.settings.knowledge_topic_rerank_enabled,
            "rrfK": self.settings.knowledge_rrf_k,
            "rrfVectorWeight": self.settings.knowledge_hybrid_vector_weight,
            "rrfBm25Weight": self.settings.knowledge_hybrid_bm25_weight,
            "hybridVectorWeight": self.settings.knowledge_hybrid_vector_weight,
            "hybridBm25Weight": self.settings.knowledge_hybrid_bm25_weight,
            "adaptiveFusionEnabled": self.settings.knowledge_adaptive_fusion_enabled,
            "bm25ConfidenceThreshold": self.settings.knowledge_bm25_confidence_threshold,
            "lowConfidenceVectorWeight": self.settings.knowledge_low_confidence_vector_weight,
            "rerankEnabled": self.settings.knowledge_rerank_enabled,
            "confidenceEnabled": self.settings.knowledge_confidence_enabled,
            "confidenceFailClosed": self.settings.knowledge_confidence_fail_closed,
            "confidenceCalibrationPath": self.settings.knowledge_confidence_calibration_path,
            "confidenceCalibrationLoaded": calibration is not None,
            "confidenceCalibrationError": confidence_error,
            "lastRetrievalAccepted": last_decision.accepted if last_decision else None,
            "lastRetrievalConfidence": last_decision.confidence if last_decision else None,
            "vectorError": vector_error,
        }

    def rebuild_vector_index(self) -> int:
        if not self.vector_store.can_embed:
            raise RuntimeError(getattr(self.vector_store, "error", "") or "Chroma 向量库不可用")
        state = self._shared_state()
        lock = state.lock if state is not None else threading.RLock()
        with lock:
            rows = self.db.query(KnowledgeChunk).order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc()).all()
            try:
                self._sync_vector_chunks(rows, take_snapshot=True)
                self.db.commit()
                if state is not None:
                    state.vector_synced_signature = self._corpus_signature(rows)
            except Exception as exc:
                self.db.rollback()
                raise RuntimeError("vector rebuild failed") from exc
            return len(rows)

    def backup_vector_index(self) -> str:
        if not self.vector_store.can_embed:
            raise RuntimeError(getattr(self.vector_store, "error", "") or "Chroma 向量库不可用")
        snapshot = self.vector_store.snapshot()
        if snapshot is None:
            raise RuntimeError("Chroma 持久化目录不存在，无法生成快照")
        return snapshot

    def ingest(self, source: str, content: str, *, take_snapshot: bool = True) -> int:
        chunks = chunk_text(content, self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap)
        if not chunks or len(chunks) > 1500:
            raise ValueError("invalid knowledge size")

        state = self._shared_state()
        lock = state.lock if state is not None else threading.RLock()
        with lock:
            self._invalidate_cached_corpus_state("knowledge corpus changed; recalibration required")

            # Compute embeddings BEFORE mutating DB or Chroma so failures never split state.
            embeddings: list[list[float]] | None = None
            if self.vector_store.can_embed:
                try:
                    embeddings = self.vector_store.embed_documents(chunks)
                except Exception as exc:
                    self._handle_vector_error("index", exc)

            old_ids = [
                row_id
                for (row_id,) in self.db.query(KnowledgeChunk.id).filter(KnowledgeChunk.source == source).all()
            ]
            self.db.query(KnowledgeChunk).filter(KnowledgeChunk.source == source).delete()
            rows = []
            for index, chunk in enumerate(chunks):
                embedding_json = (
                    serialize_embedding(embeddings[index], self.vector_store.fingerprint)
                    if embeddings is not None
                    else None
                )
                row = KnowledgeChunk(
                    source=source,
                    source_index=index,
                    content=chunk,
                    embedding_json=embedding_json,
                )
                self.db.add(row)
                rows.append(row)
            try:
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise

            if embeddings is not None and self.vector_store.can_embed:
                try:
                    self.vector_store.upsert_chunks(rows, embeddings, take_snapshot=take_snapshot)
                    if old_ids:
                        self.vector_store.delete_ids(old_ids)
                except Exception as exc:
                    self._handle_vector_error("index", exc)
            return len(chunks)

    def ingest_file(self, filename: str, data: bytes) -> int:
        if not filename.lower().endswith((".md", ".markdown", ".txt", ".pdf")) or not 0 < len(data) <= 5 * 1024**2:
            raise ValueError("expected PDF or Markdown up to 5 MiB")
        lower = filename.lower()
        if lower.endswith(".pdf"):
            text = extract_pdf(data)
        else:
            text = data.decode("utf-8-sig")
        if len(text) > 500_000 or "\x00" in text:
            raise ValueError("invalid knowledge text")
        return self.ingest(filename, text)

    def retrieve(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        return self.retrieve_with_confidence(query, top_k).results

    def retrieve_with_confidence(self, query: str, top_k: int | None = None, *, rewrite: str = "") -> RetrievalDecision:
        top_k = top_k or self.settings.knowledge_top_k
        candidate_k = self._candidate_k(top_k)
        chunks = self._load_chunks_lightweight()
        if not chunks:
            return self._record_decision(
                RetrievalDecision(
                    results=[],
                    accepted=False,
                    confidence=0.0,
                    threshold=None,
                    reason="no_candidates",
                    features={},
                    message=self.settings.knowledge_confidence_refusal_message,
                )
            )
        bm25_index = self._get_bm25_index(chunks)
        # Primary retrieval is an explicit three-stage pipeline:
        # Chroma semantic recall + BM25 lexical recall -> weighted RRF -> rerank.
        vector_results = self._retrieve_vector(query, candidate_k, chunks_by_id={c.id: c for c in chunks if c.id is not None})
        bm25_results = self._retrieve_bm25(query, candidate_k, chunks, bm25_index=bm25_index)
        # The original query controls both dense retrieval and local-fact checks.
        rewritten = (
            self._retrieve_bm25(rewrite[:120], candidate_k, chunks, bm25_index=bm25_index)
            if rewrite.strip() and rewrite.strip() != query.strip()
            else []
        )
        ranked = self._fuse_and_rerank(query, vector_results, bm25_results, top_k, rewritten)
        if not ranked:
            return self._record_decision(
                RetrievalDecision(
                    results=[],
                    accepted=False,
                    confidence=0.0,
                    threshold=None,
                    reason="no_candidates",
                    features={},
                    message=self.settings.knowledge_confidence_refusal_message,
                )
            )
        from app.services.retrieval_confidence import extract_confidence_features
        features = extract_confidence_features(query, vector_results, bm25_results, ranked)
        if features["unsupportedExactLocalFact"]:
            return self._record_decision(
                RetrievalDecision(
                    [],
                    False,
                    0.0,
                    None,
                    "unsupported_exact_fact",
                    features,
                    self.settings.knowledge_confidence_refusal_message,
                )
            )
        if not self.settings.knowledge_confidence_enabled:
            return self._record_decision(
                RetrievalDecision(
                    results=self._expand_best(ranked, top_k),
                    accepted=True,
                    confidence=None,
                    threshold=None,
                    reason="confidence_disabled",
                    features={},
                )
            )

        calibration = self._load_confidence_calibration(chunks=chunks)
        if calibration is None:
            accepted = not self.settings.knowledge_confidence_fail_closed
            return self._record_decision(
                RetrievalDecision(
                    results=self._expand_best(ranked, top_k) if accepted else [],
                    accepted=accepted,
                    confidence=None,
                    threshold=None,
                    reason="calibration_unavailable",
                    features=features,
                    message="" if accepted else self.settings.knowledge_confidence_refusal_message,
                )
            )
        confidence = calibration.predict(features)
        accepted = confidence >= calibration.threshold
        return self._record_decision(
            RetrievalDecision(
                results=self._expand_best(ranked, top_k) if accepted else [],
                accepted=accepted,
                confidence=confidence,
                threshold=calibration.threshold,
                reason="accepted" if accepted else "below_confidence_threshold",
                features=features,
                message="" if accepted else (calibration.refusal_message or self.settings.knowledge_confidence_refusal_message),
            )
        )

    def _invalidate_cached_corpus_state(self, reason: str = "") -> None:
        self._confidence_calibration = None
        self._confidence_error = reason
        state = self._shared_state()
        if state is not None:
            state.confidence_calibration = None
            state.confidence_calibration_key = None
            state.confidence_error = reason
            state.bm25_index = None
            state.corpus_fp_signature = None
            state.corpus_fp_value = None
            state.vector_synced_signature = None

    def _load_chunks_lightweight(self) -> list[KnowledgeChunk]:
        return (
            self.db.query(KnowledgeChunk)
            .options(
                load_only(
                    KnowledgeChunk.id,
                    KnowledgeChunk.source,
                    KnowledgeChunk.source_index,
                    KnowledgeChunk.content,
                )
            )
            .order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc())
            .all()
        )

    @staticmethod
    def _corpus_signature(chunks: list[KnowledgeChunk]) -> str:
        digest = hashlib.sha256()
        for row in chunks:
            digest.update(f"{row.id}\0{row.source}\0{row.source_index}\0{row.content}\0".encode("utf-8"))
        return digest.hexdigest()

    def _get_bm25_index(self, chunks: list[KnowledgeChunk]) -> _BM25Index:
        signature = self._corpus_signature(chunks)
        state = self._shared_state()
        if state is not None and state.bm25_index is not None and state.bm25_index.signature == signature:
            return state.bm25_index
        index = _build_bm25_index(signature, chunks)
        if state is not None:
            with state.lock:
                state.bm25_index = index
        return index

    def _load_confidence_calibration(self, chunks: list[KnowledgeChunk] | None = None):
        corpus_fp = self.corpus_fingerprint(chunks=chunks)
        ranker_fp = self.ranker_fingerprint()
        emb_fp = self.vector_store.fingerprint
        cache_key = (emb_fp, corpus_fp, ranker_fp)
        state = self._shared_state()
        if (
            state is not None
            and state.confidence_calibration is not None
            and state.confidence_calibration_key == cache_key
        ):
            self._confidence_calibration = state.confidence_calibration
            self._confidence_error = ""
            return self._confidence_calibration
        if self._confidence_calibration is not None and state is None:
            return self._confidence_calibration
        try:
            from app.services.retrieval_confidence import load_calibration

            path = Path(self.settings.knowledge_confidence_calibration_path)
            if not path.is_absolute():
                path = self.settings.project_root / path
            calibration = load_calibration(
                path,
                embedding_fingerprint=emb_fp,
                corpus_fingerprint=corpus_fp,
                ranker_fingerprint=ranker_fp,
            )
            self._confidence_calibration = calibration
            self._confidence_error = ""
            if state is not None:
                with state.lock:
                    state.confidence_calibration = calibration
                    state.confidence_calibration_key = cache_key
                    state.confidence_error = ""
        except Exception as exc:
            self._confidence_calibration = None
            self._confidence_error = f"{type(exc).__name__}: {exc}"
            if state is not None:
                with state.lock:
                    state.confidence_calibration = None
                    state.confidence_calibration_key = None
                    state.confidence_error = self._confidence_error
            logger.warning("Retrieval confidence calibration unavailable: %s", self._confidence_error)
        return self._confidence_calibration

    def ranker_fingerprint(self) -> str:
        fields = ("top_k", "candidate_k", "rrf_k", "hybrid_vector_weight", "hybrid_bm25_weight",
                  "adaptive_fusion_enabled", "low_confidence_vector_weight", "bm25_confidence_threshold",
                  "rerank_enabled", "topic_rerank_enabled", "facet_rerank_enabled", "vector_enabled")
        config = {key: getattr(self.settings, "knowledge_" + key) for key in fields}
        if self.settings.chroma_search_ef is not None:
            config["chromaSearchEf"] = self.settings.chroma_search_ef
        config["version"] = "topic-rank-v3.3"
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    def corpus_fingerprint(self, chunks: list[KnowledgeChunk] | None = None) -> str:
        rows = chunks if chunks is not None else self._load_chunks_lightweight()
        signature = self._corpus_signature(rows)
        state = self._shared_state()
        if state is not None and state.corpus_fp_signature == signature and state.corpus_fp_value is not None:
            return state.corpus_fp_value
        digest = hashlib.sha256()
        for row in rows:
            digest.update(f"{row.source}\0{row.source_index}\0{row.content}\0".encode("utf-8"))
        value = digest.hexdigest()
        if state is not None:
            with state.lock:
                state.corpus_fp_signature = signature
                state.corpus_fp_value = value
        return value

    def retrieve_bm25_only(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Run the exact fallback path for evaluation and production regression gates."""
        top_k = top_k or self.settings.knowledge_top_k
        candidate_k = self._candidate_k(top_k)
        chunks = self._load_chunks_lightweight()
        bm25_index = self._get_bm25_index(chunks) if chunks else None
        bm25_results = self._retrieve_bm25(query, candidate_k, chunks, bm25_index=bm25_index)
        ranked = self._fuse_and_rerank(query, [], bm25_results, top_k)
        return self._expand_best(ranked, top_k) if ranked else []

    def retrieve_vector_only(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Return raw dense-retrieval results without BM25, RRF, or reranking.

        This route is intentionally evaluation-oriented: keeping it free of
        lexical reranking makes BGE/Chroma recall quality directly observable.
        """
        top_k = top_k or self.settings.knowledge_top_k
        return self._retrieve_vector(query, top_k)

    def _retrieve_bm25(
        self,
        query: str,
        top_k: int,
        chunks: list[KnowledgeChunk] | None = None,
        *,
        bm25_index: _BM25Index | None = None,
    ) -> list[SearchResult]:
        if bm25_index is not None:
            scores = _bm25_scores_from_index(query, bm25_index)
            ranked = [
                SearchResult(chunk_id, source, content, scores[chunk_id])
                for chunk_id, source, content, _, _ in bm25_index.documents
                if chunk_id in scores
            ]
            ranked.sort(key=lambda item: item.score, reverse=True)
            return ranked[:top_k]
        chunks = chunks if chunks is not None else self._load_chunks_lightweight()
        scores = bm25_scores(query, chunks)
        ranked = [
            SearchResult(chunk.id, chunk.source, chunk.content, scores.get(chunk.id, 0.0))
            for chunk in chunks
            if chunk.id is not None and scores.get(chunk.id, 0.0) > 0
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    def _fuse_and_rerank(
        self,
        query: str,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
        top_k: int,
        rewritten: list[SearchResult] | None = None,
    ) -> list[SearchResult]:
        # An explicit zero disables a hybrid source. An adaptive zero
        # only excludes that source from the RRF component.
        if vector_results and bm25_results:
            if self.settings.knowledge_hybrid_vector_weight <= 0:
                vector_results = []
            elif self.settings.knowledge_hybrid_bm25_weight <= 0:
                bm25_results, rewritten = [], []
        vector_weight, bm25_weight = self._fusion_weights(vector_results, bm25_results)
        if vector_weight == 0.0 and bm25_weight == 0.0:
            vector_weight = 1.0 if vector_results else 0.0
            bm25_weight = 1.0 if bm25_results else 0.0
        fused = reciprocal_rank_fusion(
            [(vector_results, vector_weight), (bm25_results, bm25_weight)],
            rrf_k=self.settings.knowledge_rrf_k,
        )
        enhanced = self.settings.knowledge_rerank_enabled and self.settings.knowledge_topic_rerank_enabled
        if not enhanced:
            return self._rerank(query, fused[:self._candidate_k(top_k)], top_k)
        # Rerank the union before truncation. No single route can veto a hit.
        seen = {result_key(r) for r in fused}
        for item in [*vector_results, *bm25_results, *(rewritten or [])]:
            if result_key(item) not in seen:
                fused.append(replace_score(item, 0.0))
                seen.add(result_key(item))
        return self._rerank(query, fused, top_k, routes=(bm25_results, vector_results, rewritten or []))

    def _fusion_weights(
        self,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
    ) -> tuple[float, float]:
        """Protect confident lexical hits while using vectors as semantic rescue.

        Both routes are recalled before this decision. The threshold is corpus-
        dependent and must be retuned after material knowledge-base changes.
        """
        if vector_results and bm25_results and self.settings.knowledge_adaptive_fusion_enabled:
            threshold = max(0.0, self.settings.knowledge_bm25_confidence_threshold)
            if bm25_results[0].score <= threshold:
                vector_weight = min(1.0, max(0.0, self.settings.knowledge_low_confidence_vector_weight))
                return vector_weight, 1.0 - vector_weight
            return 0.0, 1.0
        vector_weight = max(0.0, self.settings.knowledge_hybrid_vector_weight) if vector_results else 0.0
        bm25_weight = max(0.0, self.settings.knowledge_hybrid_bm25_weight) if bm25_results else 0.0
        return vector_weight, bm25_weight

    def _rerank(self, query: str, candidates: list[SearchResult], top_k: int, *, routes=None) -> list[SearchResult]:
        if not self.settings.knowledge_rerank_enabled:
            return candidates[:top_k]
        if routes:
            from app.services.topic_rank import query_topics, topic_score
            topics = query_topics(query)
            ranks = [{result_key(item): 1 / math.sqrt(pos) for pos, item in enumerate(route, 1)}
                     for route in routes]

            def score(item):
                lexical, dense, reformulated = (rank.get(result_key(item), 0.) for rank in ranks)
                support = topic_score(topics, item.content)
                return (.40 * lexical + .30 * dense + .10 * reformulated
                        + .12 * item.score + .08 * query_token_coverage(query, item.content)
                        + .35 * support)

            reranked = [replace_score(item, score(item)) for item in candidates]
            ordered = sorted(reranked, key=lambda r: r.score, reverse=True)
            if self.settings.knowledge_facet_rerank_enabled:
                return select_facets(query, ordered, top_k)
            return ordered[:top_k]
        reranked = [
            replace_score(item, rerank_score(query, item.content, item.score))
            for item in candidates
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]

    def _candidate_k(self, top_k: int) -> int:
        return max(top_k, self.settings.knowledge_candidate_k)

    def _retrieve_vector(
        self,
        query: str,
        top_k: int,
        *,
        chunks_by_id: dict[int, KnowledgeChunk] | None = None,
    ) -> list[SearchResult]:
        if not self.vector_store.can_embed:
            return []
        try:
            self._ensure_vector_index()
            query_embedding = self.vector_store.embed_query(query)
            hits = self.vector_store.query(query_embedding, top_k)
        except Exception as exc:
            self._handle_vector_error("retrieve", exc)
            return []
        results = []
        for hit in hits:
            chunk = None
            if hit.chunk_id is not None:
                chunk = chunks_by_id.get(hit.chunk_id) if chunks_by_id is not None else self.db.get(KnowledgeChunk, hit.chunk_id)
            if not chunk or (chunk.source, chunk.source_index, chunk.content) != (hit.source, hit.source_index, hit.content):
                continue
            results.append(
                SearchResult(
                    chunk.id,
                    chunk.source,
                    chunk.content,
                    hit.score,
                )
            )
        return results

    def _ensure_vector_index(self) -> None:
        state = self._shared_state()
        lock = state.lock if state is not None else threading.RLock()
        with lock:
            lightweight = self._load_chunks_lightweight()
            if not lightweight:
                return
            signature = self._corpus_signature(lightweight)
            if (
                state is not None
                and state.vector_synced_signature == signature
                and self.vector_store.count() == len(lightweight)
            ):
                return
            rows = self.db.query(KnowledgeChunk).order_by(KnowledgeChunk.source.asc(), KnowledgeChunk.source_index.asc()).all()
            if (
                self.vector_store.count() == len(rows)
                and all(
                    parse_embedding(row.embedding_json, self.vector_store.fingerprint) is not None
                    for row in rows
                )
                and self.vector_store.has_exact_chunk_ids(rows)
            ):
                if state is not None:
                    state.vector_synced_signature = signature
                return
            # Sync vectors and backfill missing DB embeddings using an isolated session
            # so read-path retrieval never prematurely commits the caller's transaction.
            embeddings = self._embeddings_for_chunks(rows)
            self.vector_store.sync_chunks(rows, embeddings, take_snapshot=False)
            try:
                backfill_db = sessionmaker(bind=self.db.get_bind(), autoflush=False, autocommit=False)()
                try:
                    for row, embedding in zip(rows, embeddings):
                        serialized = serialize_embedding(embedding, self.vector_store.fingerprint)
                        if row.embedding_json != serialized:
                            target = backfill_db.get(KnowledgeChunk, row.id)
                            if target is not None:
                                target.embedding_json = serialized
                    backfill_db.commit()
                finally:
                    backfill_db.close()
            except Exception as exc:
                logger.warning("Knowledge embedding backfill skipped: %s", exc)
            if state is not None:
                state.vector_synced_signature = signature

    def _delete_vector_source(self, source: str) -> None:
        if not self.vector_store.can_embed:
            return
        try:
            self.vector_store.delete_source(source)
        except Exception as exc:
            self._handle_vector_error("delete_source", exc)

    def _index_vector_chunks(self, chunks: list[KnowledgeChunk]) -> None:
        if not chunks or not self.vector_store.can_embed:
            return
        try:
            embeddings = self._embeddings_for_chunks(chunks)
            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding_json = serialize_embedding(embedding, self.vector_store.fingerprint)
            self.vector_store.upsert_chunks(chunks, embeddings, take_snapshot=False)
        except Exception as exc:
            self._handle_vector_error("index", exc)

    def _sync_vector_chunks(self, chunks: list[KnowledgeChunk], *, take_snapshot: bool = False) -> None:
        if not self.vector_store.can_embed:
            raise RuntimeError("vector store unavailable")
        embeddings = self._embeddings_for_chunks(chunks)
        self.vector_store.sync_chunks(chunks, embeddings, take_snapshot=take_snapshot)
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding_json = serialize_embedding(embedding, self.vector_store.fingerprint)

    def _embeddings_for_chunks(self, chunks: list[KnowledgeChunk]) -> list[list[float]]:
        embeddings: list[list[float] | None] = []
        missing_indexes = []
        missing_texts = []
        for index, chunk in enumerate(chunks):
            embedding = parse_embedding(chunk.embedding_json, self.vector_store.fingerprint)
            embeddings.append(embedding)
            if embedding is None:
                missing_indexes.append(index)
                missing_texts.append(chunk.content)
        if missing_texts:
            new_embeddings = self.vector_store.embed_documents(missing_texts)
            for index, embedding in zip(missing_indexes, new_embeddings):
                embeddings[index] = embedding
        resolved = [embedding for embedding in embeddings if embedding is not None]
        if len(resolved) != len(chunks):
            raise ValueError("Embedding response count did not match knowledge chunks.")
        return resolved

    def _handle_vector_error(self, action: str, exc: Exception) -> None:
        if self.settings.knowledge_vector_required:
            raise exc
        logger.warning(
            "%s %s failed; falling back to %s: %s",
            PRIMARY_RETRIEVAL_LABEL,
            action,
            FALLBACK_RETRIEVAL_LABEL,
            exc,
        )

    def _expand_best(self, ranked: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not ranked:
            return []
        best = ranked[0]
        expanded = self._expand(best)
        results = [expanded]
        for item in ranked[1:]:
            if item.chunk_id != expanded.chunk_id and len(results) < top_k:
                results.append(item)
        return results

    def _expand(self, result: SearchResult) -> SearchResult:
        if result.chunk_id is None or (result.source, result.content) in _curated_passages(
                self.settings.knowledge_chunk_size, self.settings.knowledge_chunk_overlap):
            return result
        chunk = self.db.get(KnowledgeChunk, result.chunk_id)
        if chunk is None:
            return result
        neighbors = (
            self.db.query(KnowledgeChunk)
            .options(load_only(KnowledgeChunk.content, KnowledgeChunk.source_index))
            .filter(KnowledgeChunk.source == chunk.source)
            .filter(KnowledgeChunk.source_index >= max(0, chunk.source_index - 1))
            .filter(KnowledgeChunk.source_index <= chunk.source_index + 1)
            .order_by(KnowledgeChunk.source_index.asc())
            .all()
        )
        return SearchResult(chunk.id, chunk.source, "\n\n".join(item.content for item in neighbors), result.score)


def hybrid_score(query: str, content: str) -> float:
    return token_cosine(query, content) * 0.75 + keyword_score(query, content) * 0.25


def _build_bm25_index(signature: str, chunks: list[KnowledgeChunk]) -> _BM25Index:
    documents = []
    doc_freqs: dict[str, int] = {}
    total_length = 0
    for chunk in chunks:
        if chunk.id is None:
            continue
        token_counts = counts(tokenize(chunk.content))
        doc_len = sum(token_counts.values())
        total_length += doc_len
        documents.append((int(chunk.id), chunk.source, chunk.content, token_counts, doc_len))
        for term in token_counts:
            doc_freqs[term] = doc_freqs.get(term, 0) + 1
    avg_len = (total_length / len(documents)) if documents else 1.0
    return _BM25Index(
        signature=signature,
        documents=tuple(documents),
        doc_freqs=doc_freqs,
        average_length=avg_len or 1.0,
    )


def _bm25_scores_from_index(query: str, index: _BM25Index) -> dict[int, float]:
    query_terms = counts(tokenize(query))
    total_docs = len(index.documents)
    if not query_terms or total_docs == 0:
        return {}
    k1 = 1.5
    b = 0.75
    scores: dict[int, float] = {}
    for chunk_id, _, _, token_counts, doc_length in index.documents:
        score = 0.0
        length_norm = k1 * (1.0 - b + b * doc_length / index.average_length)
        for term, query_frequency in query_terms.items():
            term_frequency = token_counts.get(term, 0)
            if term_frequency == 0:
                continue
            doc_frequency = index.doc_freqs.get(term, 0)
            idf = math.log(1.0 + (total_docs - doc_frequency + 0.5) / (doc_frequency + 0.5))
            query_boost = 1.0 + math.log(query_frequency)
            score += idf * query_boost * (term_frequency * (k1 + 1.0)) / (term_frequency + length_norm)
        if score > 0:
            scores[chunk_id] = score
    return scores


def bm25_scores(query: str, chunks: list[KnowledgeChunk]) -> dict[int, float]:
    if not chunks:
        return {}
    return _bm25_scores_from_index(query, _build_bm25_index("", chunks))


def rerank_score(query: str, content: str, rrf_score: float) -> float:
    lexical = hybrid_score(query, content)
    coverage = query_token_coverage(query, content)
    phrase = phrase_score(query, content)
    return rrf_score * 0.55 + lexical * 0.25 + coverage * 0.15 + phrase * 0.05


def query_token_coverage(query: str, content: str) -> float:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    content_tokens = set(tokenize(content))
    return len(query_tokens & content_tokens) / len(query_tokens)


def phrase_score(query: str, content: str) -> float:
    normalized_query = compact_text(query)
    if not normalized_query:
        return 0.0
    normalized_content = compact_text(content)
    if normalized_query in normalized_content:
        return 1.0
    return keyword_score(query, content)


def compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def reciprocal_rank_fusion(
    rankings: list[tuple[list[SearchResult], float]],
    rrf_k: int = 60,
) -> list[SearchResult]:
    """Fuse ranked result lists without comparing route-specific raw scores.

    Chroma cosine scores and BM25 scores live on different scales. Weighted RRF
    uses only each route's rank, then normalizes the fused scores for reranking.
    """

    k = max(1, int(rrf_k))
    candidates: dict[Hashable, RetrievalCandidate] = {}
    for results, weight in rankings:
        route_weight = max(0.0, float(weight))
        if route_weight == 0.0:
            continue
        seen: set[Hashable] = set()
        for rank, item in enumerate(results, start=1):
            key = result_key(item)
            if key in seen:
                continue
            seen.add(key)
            candidate = candidates.get(key)
            if candidate is None:
                candidate = RetrievalCandidate(result=item)
                candidates[key] = candidate
            candidate.rrf_score += route_weight / (k + rank)

    if not candidates:
        return []
    highest = max(candidate.rrf_score for candidate in candidates.values()) or 1.0
    fused = [
        replace_score(candidate.result, candidate.rrf_score / highest)
        for candidate in candidates.values()
    ]
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused


def result_key(result: SearchResult) -> Hashable:
    return result.chunk_id if result.chunk_id is not None else (result.source, result.content)


def replace_score(result: SearchResult, score: float) -> SearchResult:
    return SearchResult(result.chunk_id, result.source, result.content, score)


def serialize_embedding(embedding: list[float], fingerprint: str) -> str:
    return json.dumps(
        {"fingerprint": fingerprint, "vector": embedding},
        separators=(",", ":"),
    )


def parse_embedding(raw: str | None, expected_fingerprint: str | None = None) -> list[float] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        fingerprint = data.get("fingerprint")
        if expected_fingerprint is not None and fingerprint != expected_fingerprint:
            return None
        data = data.get("vector")
    elif expected_fingerprint is not None:
        # Legacy vectors did not record their model. Reusing them after a provider
        # switch can cause silent semantic corruption or a Chroma dimension error.
        return None
    if not isinstance(data, list) or not data:
        return None
    if not all(isinstance(item, (int, float)) for item in data):
        return None
    return [float(item) for item in data]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", text.lower())
    grams = words[:]
    compact = "".join(ch for ch in text.lower() if "\u4e00" <= ch <= "\u9fff")
    grams.extend(compact[i:i + 2] for i in range(max(0, len(compact) - 1)))
    return [item for item in grams if item.strip()]


def token_cosine(left: str, right: str) -> float:
    left_counts = counts(tokenize(left))
    right_counts = counts(tokenize(right))
    if not left_counts or not right_counts:
        return 0.0
    dot = sum(value * right_counts.get(key, 0) for key, value in left_counts.items())
    left_norm = math.sqrt(sum(value * value for value in left_counts.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counts.values()))
    return 0.0 if left_norm == 0 or right_norm == 0 else dot / (left_norm * right_norm)


def keyword_score(query: str, content: str) -> float:
    terms = [term for term in re.split(r"[\s，。！？、；：,.!?;:]+", query.lower()) if len(term) >= 2]
    if not terms:
        return 0.0
    lower = content.lower()
    matched = sum(1 for term in terms if term in lower)
    return min(1.0, matched / len(terms))


def counts(values: list[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def extract_pdf(data: bytes) -> str:
    from io import BytesIO

    if not data.startswith(b"%PDF-"):
        raise ValueError("invalid PDF")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 100:
            raise ValueError("unsupported PDF")
        pages, count = [], 0
        for page in reader.pages:
            text = page.extract_text() or ""
            count += len(text)
            if count > 500_000:
                raise ValueError("PDF text too large")
            pages.append(text)
        return "\n".join(pages)
    except Exception as exc:
        raise ValueError("unsupported PDF") from exc


def select_facets(query: str, ranked: list[SearchResult], top_k: int) -> list[SearchResult]:
    """Preserve first hit, then reward new evidence for separate clauses."""
    from app.services.topic_rank import query_topics, topic_score
    parts = [s.strip() for s in re.split(r"[。？?！!；;，,]|另外|同时|还想|以及", query[:512])
             if len(s.strip()) >= 5][:4]
    if len(parts) < 2 or top_k < 2 or len(ranked) < 2:
        return ranked[:top_k]
    facets = [(s, query_topics(s)) for s in parts]
    features = [[.6 * query_token_coverage(s, item.content)
                 + .4 * min(1., topic_score(topics, item.content))
                 for s, topics in facets] for item in ranked]
    remaining = list(range(1, len(ranked)))
    chosen = [ranked[0]]
    covered = features[0]
    while remaining and len(chosen) < top_k:
        def utility(i):
            added = sum(max(0., x-y) for x, y in zip(features[i], covered))
            return ranked[i].score + .35 * added
        best = max(remaining, key=utility)
        remaining.remove(best)
        chosen.append(ranked[best])
        covered = [max(x, y) for x, y in zip(features[best], covered)]
    return chosen
