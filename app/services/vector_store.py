from __future__ import annotations

import hashlib
import math
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings
from app.models.entities import KnowledgeChunk
from app.services.ai import get_sync_http_client
from app.services.privacy import PrivacySanitizer


PRIMARY_RETRIEVAL_LABEL = "Chroma vector + BM25 dual recall + weighted RRF + local reranker"
FALLBACK_RETRIEVAL_LABEL = "local BM25 + local reranker"
_ORIGINAL_HTTPX_POST = httpx.post
_VECTOR_STORE_CACHE_LOCK = threading.RLock()
_VECTOR_STORE_CACHE: dict[tuple[Any, ...], "ChromaKnowledgeStore"] = {}


def clear_vector_store_cache() -> None:
    with _VECTOR_STORE_CACHE_LOCK:
        _VECTOR_STORE_CACHE.clear()


def get_cached_vector_store(settings: Settings) -> "ChromaKnowledgeStore":
    persist_path = Path(settings.chroma_persist_dir)
    if not persist_path.is_absolute():
        persist_path = settings.project_root / persist_path
    provider = settings.embedding_provider.strip().lower()
    model = (
        settings.ollama_embedding_model.strip()
        if provider == "ollama"
        else (settings.embedding_api_model or settings.openai_embedding_model).strip()
    )
    endpoint = (
        settings.ollama_base_url.strip()
        if provider == "ollama"
        else (settings.embedding_api_base_url or settings.openai_base_url).strip()
    )
    key = (
        bool(settings.knowledge_vector_enabled),
        bool(settings.knowledge_vector_required),
        provider,
        model,
        endpoint,
        str(persist_path.resolve()),
        settings.chroma_collection_name.strip(),
        settings.chroma_search_ef,
        settings.embedding_query_instruction.strip(),
        bool(settings.embedding_external_redact_pii),
    )
    with _VECTOR_STORE_CACHE_LOCK:
        cached = _VECTOR_STORE_CACHE.get(key)
        if cached is not None:
            # Verify cached PersistentClient has not been stopped externally (e.g. in tests).
            client = getattr(cached, "client", None)
            system = getattr(client, "_system", None)
            if system is None or getattr(system, "_running", True):
                return cached
            _VECTOR_STORE_CACHE.pop(key, None)
        store = ChromaKnowledgeStore(settings)
        _VECTOR_STORE_CACHE[key] = store
        return store


class VectorStoreUnavailable(RuntimeError):
    pass


@dataclass
class VectorSearchHit:
    chunk_id: int | None
    source: str
    source_index: int
    content: str
    score: float


class ChromaKnowledgeStore:
    """Provider-neutral embeddings stored and queried in a versioned Chroma collection."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._io_lock = threading.RLock()
        self.provider = settings.embedding_provider.strip().lower()
        self.model = self._model_for_provider()
        self.endpoint = self._base_url_for_provider()
        self.query_strategy = self._query_strategy()
        self.fingerprint = embedding_fingerprint(
            self.provider,
            self.model,
            self.query_strategy,
            self.endpoint,
        )
        self.can_embed = False
        self.error = ""
        self.last_error = ""
        self.last_success_at: str | None = None
        if not settings.knowledge_vector_enabled:
            self.error = "Chroma 向量库未启用"
            return
        configuration_error = self._configuration_error()
        if configuration_error:
            if settings.knowledge_vector_required:
                raise VectorStoreUnavailable(configuration_error)
            self.error = f"{configuration_error}，已回退到{FALLBACK_RETRIEVAL_LABEL}"
            return
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:
            if settings.knowledge_vector_required:
                raise VectorStoreUnavailable("缺少 chromadb 依赖，无法启用 Chroma 向量检索") from exc
            self.error = f"缺少 chromadb 依赖，Chroma 向量检索不可用，已回退到{FALLBACK_RETRIEVAL_LABEL}"
            return

        try:
            self._initialize_collection(settings, chromadb, ChromaSettings)
        except Exception as exc:
            self.error = f"Chroma unavailable ({type(exc).__name__})"
            if settings.knowledge_vector_required:
                raise VectorStoreUnavailable(self.error) from exc

    def _initialize_collection(self, settings, chromadb, ChromaSettings):
        persist_dir = self._resolve_path(settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        index_version = self.fingerprint
        if settings.chroma_search_ef is not None:
            index_version = hashlib.sha256(
                f"{self.fingerprint}:ef={settings.chroma_search_ef}".encode()
            ).hexdigest()
        self.collection_name = versioned_collection_name(settings.chroma_collection_name, index_version)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={
                "hnsw:space": "cosine",
                **({"hnsw:search_ef": settings.chroma_search_ef}
                   if settings.chroma_search_ef is not None else {}),
                "embedding_provider": self.provider,
                "embedding_model": self.model,
                "embedding_fingerprint": self.fingerprint,
                "query_strategy": self.query_strategy,
            },
        )
        self.can_embed = settings.knowledge_vector_enabled

    def upsert_chunks(
        self,
        chunks: list[KnowledgeChunk],
        embeddings: list[list[float]],
        *,
        take_snapshot: bool = False,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match")
        pairs = [
            (chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
            if chunk.id is not None and chunk.content.strip()
        ]
        if not pairs:
            return 0
        ids = [self._id(chunk.id) for chunk, _ in pairs]
        documents = [chunk.content for chunk, _ in pairs]
        metadatas = [
            {"db_id": int(chunk.id), "source": chunk.source, "source_index": int(chunk.source_index)}
            for chunk, _ in pairs
        ]
        filtered_embeddings = [embedding for _, embedding in pairs]
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            with lock:
                self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=filtered_embeddings)
                if take_snapshot:
                    self.snapshot()
        else:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=filtered_embeddings)
            if take_snapshot:
                self.snapshot()
        return len(pairs)

    def sync_chunks(
        self,
        chunks: list[KnowledgeChunk],
        embeddings: list[list[float]],
        *,
        take_snapshot: bool = False,
    ) -> int:
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            with lock:
                return self._sync_chunks_unlocked(chunks, embeddings, take_snapshot=take_snapshot)
        return self._sync_chunks_unlocked(chunks, embeddings, take_snapshot=take_snapshot)

    def _sync_chunks_unlocked(
        self,
        chunks: list[KnowledgeChunk],
        embeddings: list[list[float]],
        *,
        take_snapshot: bool,
    ) -> int:
        valid_ids = {self._id(int(chunk.id)) for chunk in chunks if chunk.id is not None}
        current_ids = set(self.collection.get().get("ids", []))
        stale_ids = sorted(current_ids - valid_ids)
        if stale_ids:
            self.collection.delete(ids=stale_ids)
        return self.upsert_chunks(chunks, embeddings, take_snapshot=take_snapshot)

    def has_exact_chunk_ids(self, chunks: list[KnowledgeChunk]) -> bool:
        valid_ids = {self._id(int(chunk.id)) for chunk in chunks if chunk.id is not None}
        stored = self.collection.get(include=["documents"])
        documents = dict(zip(stored["ids"], stored["documents"]))
        return (set(documents) == valid_ids and
                all(documents[self._id(chunk.id)] == chunk.content for chunk in chunks))

    def delete_source(self, source: str) -> None:
        if not self.can_embed:
            return
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            with lock:
                self.collection.delete(where={"source": source})
        else:
            self.collection.delete(where={"source": source})

    def delete_ids(self, chunk_ids: list[int]) -> None:
        if not self.can_embed or not chunk_ids:
            return
        ids = [self._id(int(cid)) for cid in chunk_ids]
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            with lock:
                self.collection.delete(ids=ids)
        else:
            self.collection.delete(ids=ids)

    def query(self, query_embedding: list[float], top_k: int) -> list[VectorSearchHit]:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits = []
        for index, document in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = float(distances[index]) if index < len(distances) else 1.0
            hits.append(
                VectorSearchHit(
                    chunk_id=int(metadata["db_id"]) if metadata.get("db_id") is not None else None,
                    source=str(metadata.get("source", "")),
                    source_index=int(metadata.get("source_index", 0)),
                    content=document or "",
                    score=1.0 / (1.0 + max(0.0, distance)),
                )
            )
        return hits

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Backward-compatible alias for document embeddings."""
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_prepared(texts, role="document")

    def embed_query(self, text: str) -> list[float]:
        embeddings = self._embed_prepared([text], role="query")
        return embeddings[0]

    def _embed_prepared(self, texts: list[str], role: str) -> list[list[float]]:
        if not self.can_embed:
            raise VectorStoreUnavailable(self.error or "Chroma 向量检索不可用")
        if not texts:
            return []
        try:
            embeddings = self._embed([self._prepare_text(text, role) for text in texts])
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise
        self.last_error = ""
        self.last_success_at = datetime.now(timezone.utc).isoformat()
        return embeddings

    def snapshot(self) -> str | None:
        if not self.can_embed:
            return None
        if not self.persist_dir.exists():
            return None
        lock = getattr(self, "_io_lock", None)
        if lock is not None:
            with lock:
                return self._snapshot_unlocked()
        return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> str | None:
        if not self.persist_dir.exists():
            return None
        snapshot_root = self._resolve_path(self.settings.chroma_snapshot_dir)
        snapshot_root.mkdir(parents=True, exist_ok=True)
        destination = snapshot_root / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        shutil.copytree(self.persist_dir, destination)
        self._prune_snapshots(snapshot_root)
        return str(destination)

    def count(self) -> int:
        if not self.can_embed:
            return 0
        return int(self.collection.count())

    def healthcheck(self) -> tuple[str, str]:
        """Return (UP|DOWN|UNKNOWN, detail) without generating billable embeddings."""
        if not self.can_embed:
            return "DOWN", self.error or "embedding 未配置"
        if self.provider != "ollama":
            if self.last_error:
                return "DOWN", self.last_error
            if self.last_success_at:
                return "UP", "最近一次 embedding 调用成功"
            return "UNKNOWN", "外部 embedding 未执行计费探测"
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/tags"
        try:
            response = httpx.get(
                url,
                timeout=max(0.1, float(self.settings.embedding_healthcheck_timeout_seconds)),
                trust_env=False,
            )
            response.raise_for_status()
            payload = response.json()
            models = payload.get("models", []) if isinstance(payload, dict) else []
            names = {
                str(item.get("name") or item.get("model") or "")
                for item in models
                if isinstance(item, dict)
            }
            requested = self.model if ":" in self.model else f"{self.model}:latest"
            if requested not in names:
                return "DOWN", f"Ollama 未安装 embedding 模型 {self.model}"
            return "UP", "Ollama embedding 模型已安装"
        except Exception as exc:
            return "DOWN", f"Ollama embedding 健康检查失败: {type(exc).__name__}: {exc}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        batch_size = max(1, int(self.settings.embedding_batch_size))
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [text if text.strip() else " " for text in texts[start:start + batch_size]]
            embeddings.extend(self._embed_batch(batch))
        self._validate_embeddings(embeddings, len(texts))
        return embeddings

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "ollama":
            payload = {
                "model": self.model,
                "input": texts,
                "truncate": True,
                "keep_alive": self.settings.ollama_embedding_keep_alive,
            }
            data = self._post_json(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/embed",
                payload=payload,
                headers=None,
            )
            embeddings = data.get("embeddings", [])
            self._validate_embeddings(embeddings, len(texts))
            return [[float(value) for value in embedding] for embedding in embeddings]

        payload = {
            "model": self.model,
            "input": texts,
        }
        headers = {"Authorization": f"Bearer {self._api_key_for_provider()}"}
        data = self._post_json(
            f"{self.endpoint.rstrip('/')}/embeddings",
            payload=payload,
            headers=headers,
        )
        rows = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        embeddings = [row.get("embedding") for row in rows]
        self._validate_embeddings(embeddings, len(texts))
        return [[float(value) for value in embedding] for embedding in embeddings]

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None) -> dict[str, Any]:
        retries = max(0, int(self.settings.embedding_max_retries))
        backoff = max(0.0, float(self.settings.embedding_retry_backoff_seconds))
        last_error: Exception | None = None
        trust_env = self.provider != "ollama"
        for attempt in range(retries + 1):
            try:
                if httpx.post is not _ORIGINAL_HTTPX_POST:
                    response = httpx.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.settings.embedding_timeout_seconds,
                        trust_env=trust_env,
                    )
                else:
                    # A host-level HTTP(S)/SOCKS proxy must never intercept the
                    # private Ollama endpoint or student knowledge content.
                    response = get_sync_http_client(trust_env=trust_env).post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.settings.embedding_timeout_seconds,
                    )
                retryable_status = response.status_code in {408, 409, 425, 429} or response.status_code >= 500
                if retryable_status and attempt < retries:
                    self._retry_wait(backoff, attempt)
                    continue
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回了无效 JSON")
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt >= retries:
                    break
                self._retry_wait(backoff, attempt)
            except httpx.HTTPStatusError as exc:
                raise VectorStoreUnavailable(
                    f"{self.provider} embedding 请求失败，HTTP {exc.response.status_code}"
                ) from exc
            except ValueError as exc:
                raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回了无效 JSON") from exc
        raise VectorStoreUnavailable(f"{self.provider} embedding 服务连接失败: {last_error}") from last_error

    def _retry_wait(self, backoff: float, attempt: int) -> None:
        if backoff > 0:
            time.sleep(backoff * (2 ** attempt))

    def _validate_embeddings(self, embeddings: Any, expected_count: int) -> None:
        if not isinstance(embeddings, list) or len(embeddings) != expected_count:
            raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回向量数量不匹配")
        dimensions: set[int] = set()
        for embedding in embeddings:
            if not isinstance(embedding, list) or not embedding:
                raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回了空向量")
            try:
                vector = [float(value) for value in embedding]
            except (TypeError, ValueError) as exc:
                raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回了非数值向量") from exc
            if not all(math.isfinite(value) for value in vector):
                raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回了非有限数值")
            dimensions.add(len(vector))
        if len(dimensions) != 1:
            raise VectorStoreUnavailable(f"{self.provider} embedding 接口返回的向量维度不一致")

    def _model_for_provider(self) -> str:
        if self.provider == "ollama":
            return self.settings.ollama_embedding_model.strip()
        if self.provider == "openai":
            return (self.settings.embedding_api_model or self.settings.openai_embedding_model).strip()
        return ""

    def _base_url_for_provider(self) -> str:
        if self.provider == "ollama":
            return self.settings.ollama_base_url.strip()
        if self.provider == "openai":
            return (self.settings.embedding_api_base_url or self.settings.openai_base_url).strip()
        return ""

    def _api_key_for_provider(self) -> str:
        if self.provider == "openai":
            return (self.settings.embedding_api_key or self.settings.openai_api_key).strip()
        return ""

    def _configuration_error(self) -> str:
        if self.provider not in {"ollama", "openai"}:
            return f"不支持的 EMBEDDING_PROVIDER: {self.provider or '<empty>'}"
        if not self.model:
            return f"{self.provider} embedding 模型未配置"
        if self.provider == "openai" and not self._api_key_for_provider():
            return "EMBEDDING_PROVIDER=openai 但缺少 EMBEDDING_API_KEY"
        if self.provider == "openai" and not self.endpoint:
            return "EMBEDDING_PROVIDER=openai 但缺少 EMBEDDING_API_BASE_URL"
        return ""

    def _query_strategy(self) -> str:
        lower = self.model.lower()
        if "nomic-embed-text" in lower:
            return "nomic-search-prefix-v1"
        if "qwen3-embedding" in lower:
            instruction = self.settings.embedding_query_instruction.strip()
            return f"qwen3-instruct-v1:{instruction}"
        if "embeddinggemma" in lower:
            return "embeddinggemma-retrieval-prefix-v1"
        return "symmetric-plain-v1"

    def _prepare_text(self, text: str, role: str) -> str:
        value = text if text.strip() else " "
        if self.provider == "openai" and self.settings.embedding_external_redact_pii:
            value = PrivacySanitizer().sanitize(value)
        if self.query_strategy == "nomic-search-prefix-v1":
            prefix = "search_query" if role == "query" else "search_document"
            return f"{prefix}: {value}"
        if self.query_strategy.startswith("qwen3-instruct-v1:") and role == "query":
            instruction = self.settings.embedding_query_instruction.strip()
            return f"Instruct: {instruction}\nQuery:{value}"
        if self.query_strategy == "embeddinggemma-retrieval-prefix-v1":
            if role == "query":
                return f"task: search result | query: {value}"
            return f"title: none | text: {value}"
        return value

    def _resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.settings.project_root / path

    def _prune_snapshots(self, snapshot_root: Path) -> None:
        keep = max(1, self.settings.chroma_snapshot_keep)
        snapshots = sorted([path for path in snapshot_root.iterdir() if path.is_dir()], reverse=True)
        for stale in snapshots[keep:]:
            shutil.rmtree(stale, ignore_errors=True)

    def _id(self, chunk_id: int) -> str:
        return f"knowledge-chunk-{chunk_id}"


def embedding_fingerprint(
    provider: str,
    model: str,
    query_strategy: str = "symmetric-plain-v1",
    endpoint: str = "",
) -> str:
    identity = ":".join(
        [
            provider.strip().lower(),
            endpoint.strip().rstrip("/").lower(),
            model.strip(),
            query_strategy.strip(),
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def versioned_collection_name(base_name: str, fingerprint: str) -> str:
    suffix = f"_{fingerprint[:12]}"
    prefix = (base_name.strip() or "careharbor_knowledge")[:63 - len(suffix)].rstrip("-_.")
    if len(prefix) < 3:
        prefix = "mbk"
    return f"{prefix}{suffix}"


ChromaKnowledgeVectorStore = ChromaKnowledgeStore
