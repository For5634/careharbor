"""Isolated Chroma query latency and neighbor parity; excludes embedding and SQL."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np

from app.services.vector_store import ChromaKnowledgeStore
from .coverage import DEST, prepare, sandbox


def measure(store, vectors, expected, workers):
    def query(v):
        start = perf_counter()
        hits = store.query(v.tolist(), 16)
        return (perf_counter()-start)*1000, [h.chunk_id for h in hits]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(query, vectors[:workers*2]))
        start = perf_counter()
        results = list(executor.map(query, vectors))
        elapsed = perf_counter()-start
    durations, ranks = zip(*results)
    return dict(workers=workers, count=len(results), qps=len(results)/elapsed,
                p50ms=float(np.percentile(durations, 50)), p95ms=float(np.percentile(durations, 95)),
                p99ms=float(np.percentile(durations, 99)),
                recall16=float(np.mean([len(set(r).intersection(e))/16 for r,e in zip(ranks,expected)])),
                sameTop1=float(np.mean([r[0] == e[0] for r,e in zip(ranks,expected)])))


class EphemeralStore(ChromaKnowledgeStore):
    def snapshot(self):
        # There is no persistent directory to back up in an in-memory run.
        return None


def main():
    import chromadb
    from chromadb.config import Settings
    from uuid import uuid4

    with sandbox("custom") as (settings, db, _):
        _, _, rows, batches, _, data = prepare(db)
        with np.load(DEST / "vectors.npz", allow_pickle=False) as artifact:
            if str(artifact["fingerprint"]) != data["fingerprint"] or str(artifact["checkpoint"]) != "7999e1d3359715c523056ef9478215996d62a620":
                raise ValueError("stale local embeddings")
            docs = artifact["documents"][:len(rows)]
            query_indices = {q:i for i,q in enumerate(data["questions"])}
            queries = artifact["queries"][[query_indices[c["question"]]
                                            for batch in batches.values() for c in batch]]
        for array in (queries, docs):
            if not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array,axis=1), 1., atol=1e-5):
                raise ValueError("expected normalized, finite embeddings")
        store = EphemeralStore(settings)
        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        neighbors = np.argsort(-(queries @ docs.T), axis=1, kind="stable")[:, :16]
        expected = [[rows[idx].id for idx in group] for group in neighbors]
        report = dict(version=chromadb.__version__, chunks=len(rows), dimensions=docs.shape[1],
                      fingerprint=data["fingerprint"], runs={})
        for ef in (None, 100):
            metadata = {"hnsw:space":"cosine"}
            if ef is not None:
                metadata["hnsw:search_ef"] = ef
            store.collection = client.create_collection("test-"+uuid4().hex, embedding_function=None,
                                                       metadata=metadata)
            store.can_embed = True
            store.upsert_chunks(rows, docs.tolist())
            if not store.has_exact_chunk_ids(rows):
                raise ValueError("Chroma content mismatch")
            if store.collection.metadata.get("hnsw:search_ef") != ef:
                raise ValueError("search ef mismatch")
            # Test-only probe for the installed local Chroma 0.5.x backend.
            from chromadb.segment import VectorReader
            segment = client._server._manager.get_segment(store.collection.id, VectorReader)
            graph = segment._index
            if graph.get_current_count() != len(rows) or graph.ef != segment._params.search_ef:
                raise ValueError("index not ready")
            if ef is not None and graph.ef != ef:
                raise ValueError("requested ef was not applied")
            report.setdefault("index", {})[str(ef or "default")] = dict(
                nodes=graph.get_current_count(), actualEf=graph.ef)
            report["runs"][str(ef or "default")] = [measure(store, queries, expected, n)
                                                     for n in (1,4,8)]
        print(report)
        (DEST / "storage.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

