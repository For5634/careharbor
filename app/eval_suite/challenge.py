"""Separate, direct-evidence regression set. Never merged with pilot scores."""
import argparse
import hashlib
import json
from pathlib import Path

from .dense import replay
from .retrieval import KnowledgeChunk, KnowledgeService, ROOT, sandbox, vectorizer


def load_cases(rows):
    cases = json.loads((ROOT / "datasets/corpus_challenge.json").read_text(encoding="utf8"))
    hashes = {(r.source, r.source_index): hashlib.sha256(r.content.encode()).hexdigest() for r in rows}
    if not cases or len({x["question"] for x in cases}) != len(cases):
        raise ValueError("empty or duplicate challenge questions")
    for case in cases:
        gold = {tuple(k) for k in case["evidence"]}
        if not gold or not gold <= hashes.keys() or len(gold) != len(case["evidence"]):
            raise ValueError("invalid evidence references")
        if case["evidenceSha256"] != [hashes[tuple(k)] for k in case["evidence"]]:
            raise ValueError("stale challenge evidence, review annotations")
    return cases


def benchmark(path=None):
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        rows = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        cases = load_cases(rows)
        keys = {r.id: (r.source, r.source_index) for r in rows}
        retrieve, label = replay(path, rows, cases) if path else (vectorizer(rows), "TF-IDF proxy")
        routes = {"bm25": [], "topicFallback": [], "topicRRF": []}
        for i, c in enumerate(cases, 1):
            q = c["question"]
            gold = {tuple(k) for k in c["evidence"]}
            bm = svc._retrieve_bm25(q, 16, rows)
            for name, hits in (("bm25", bm[:4]),
                               ("topicFallback", svc._fuse_and_rerank(q, [], bm, 4)),
                               ("topicRRF", svc._fuse_and_rerank(q, retrieve(q, 16), bm, 4))):
                got = [keys[h.chunk_id] for h in hits]
                routes[name].append(dict(number=i, top4=got, missing=sorted(gold.difference(got)),
                                         recall=len(gold.intersection(got)) / len(gold)))
        metrics = {name: dict(recallAt4=sum(v["recall"] for v in values)/len(values),
                              complete=sum(not v["missing"] for v in values))
                   for name, values in routes.items()}
        return dict(vector=label, questions=len(cases), metrics=metrics, details=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-scores", type=Path)
    parser.add_argument("--output", type=Path, default=Path("target/corpus_review/challenge"))
    args = parser.parse_args()
    result = benchmark(args.dense_scores)
    args.output.mkdir(parents=True, exist_ok=True)
    name = "dense" if args.dense_scores else "proxy"
    (args.output / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(result["metrics"])
