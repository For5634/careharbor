"""Offline vector surrogate. It measures fusion mechanics, not BGE quality."""
import math
import re
from collections import Counter

from app.rag_eval.runner import (build_chunk_lookup, evaluate_retrieved, load_dataset,
                                 summarize, validate_ground_truth)
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.retrieval_confidence import extract_confidence_features
from app.models.entities import KnowledgeChunk
from .replay import ROOT, sandbox


def grams(text):
    t = re.sub(r"\s+", "", text.lower())
    return Counter(t[i:i+n] for n in (2, 3) for i in range(len(t)-n+1))


def vectorizer(rows):
    df = Counter()
    for row in rows:
        df.update(grams(row.content).keys())

    def vector(text):
        values = {k: (1 + math.log(v)) * (1 + math.log((1+len(rows))/(1+df[k])))
                  for k, v in grams(text).items() if k in df}
        norm = math.sqrt(sum(v*v for v in values.values())) or 1
        return {k: v/norm for k, v in values.items()}

    corpus = [(row, vector(row.content)) for row in rows]

    def retrieve(query, k):
        q = vector(query)
        hits = []
        for row, v in corpus:
            score = sum(w * v.get(t, 0) for t, w in q.items())
            if score > 0:
                hits.append(SearchResult(row.id, row.source, row.content, score))
        return sorted(hits, key=lambda item: -item.score)[:k]
    return retrieve


def detail(results):
    answerable = [r for r in results if r["answerable"]]
    relevant = [r for r in answerable if any(g["relevance"] == 3 for g in r["qrels"])]
    return dict(
        directRecallAt4=sum(sum(i["relevance"] == 3 for i in r["retrieved"][:4]) /
                            sum(g["relevance"] == 3 for g in r["qrels"]) for r in relevant) / len(relevant),
        completeAt4=sum(r["recallAtK"] == 1 for r in answerable) / len(answerable),
        falseRefusals=[r["id"] for r in answerable if not r["retrieved"]],
        misses=[r["id"] for r in answerable if not r["hit"]],
    )


def benchmark(dense_path=None):
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        _, cases, _ = load_dataset(ROOT.parent / "rag_eval/careharbor-rag-eval.json")
        lookup = build_chunk_lookup(svc)
        validation = validate_ground_truth(cases, lookup)
        rows = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        vector = vectorizer(rows)
        label = "character 2-3 gram TF-IDF cosine proxy"
        if dense_path:
            from .dense import replay
            vector, label = replay(dense_path, rows, cases)
        routes = {name: [] for name in ("bm25", "vectorOnly" if dense_path else "vectorProxy", "fallback", "staticRRF", "adaptiveRRF", "topicFallback", "topicRRF", "guarded")}
        coverage = Counter()
        for case in cases:
            query = case["question"]
            bm = svc._retrieve_bm25(query, 16, rows)
            vec = vector(query, 16)
            settings.knowledge_topic_rerank_enabled = False
            fallback = svc._fuse_and_rerank(query, [], bm, 10)
            settings.knowledge_adaptive_fusion_enabled = False
            static = svc._fuse_and_rerank(query, vec, bm, 10)
            settings.knowledge_adaptive_fusion_enabled = True
            adaptive = svc._fuse_and_rerank(query, vec, bm, 10)
            settings.knowledge_topic_rerank_enabled = True
            topic = svc._fuse_and_rerank(query, vec, bm, 10)
            topic_fallback = svc._fuse_and_rerank(query, [], bm, 10)
            features = extract_confidence_features(query, vec, bm, topic[:4])
            guarded = [] if features["unsupportedExactLocalFact"] else topic
            coverage[case["split"] + "Vector"] += bool(vec)
            coverage[case["split"] + "Fused"] += bool(vec and bm and min(svc._fusion_weights(vec, bm)) > 0)
            for name, hits in zip(routes, (bm, vec, fallback, static, adaptive, topic_fallback, topic, guarded), strict=True):
                routes[name].append(evaluate_retrieved(hits[:10], case, 4, lookup, cutoffs=(1, 4, 10)))
        deltas = []
        for before, after in zip(routes["adaptiveRRF"], routes["topicRRF"], strict=True):
            if before["split"] == "test" and before["answerable"] and before["recallAtK"] != after["recallAtK"]:
                deltas.append(dict(id=before["id"], scenario=before["scenarioId"],
                                   before=before["recallAtK"], after=after["recallAtK"]))
        return dict(vector=label, chunks=len(rows), changedTestQueries=deltas,
                    validation=validation, coverage=dict(coverage),
                    splits={split: {name: summarize([v for v in results if v["split"] == split], 4, (1, 4, 10))
                                    | detail([v for v in results if v["split"] == split])
                                    for name, results in routes.items()} for split in ("development", "test")})
