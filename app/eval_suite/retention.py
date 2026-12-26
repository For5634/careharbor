"""Measure retention of the original evidence; new passages have no legacy judgments."""
import json
import sys
from pathlib import Path

from .blind import candidate_rows, initial_rows
from .challenge import load_cases
from .dense import replay
from .retrieval import ROOT, KnowledgeChunk, KnowledgeService, load_dataset, sandbox
from app.services.retrieval_confidence import extract_confidence_features


def evaluate(path):
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        base = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        _, cases, _ = load_dataset(ROOT.parent / "rag_eval/careharbor-rag-eval.json")
        pilot = [c for c in cases if c["split"] == "test"]
        cases = pilot + load_cases(base)
        rows = candidate_rows(initial_rows(base))
        dense, _ = replay(path, rows, cases)
        keys = {r.id: (r.source, r.source_index) for r in rows}
        results = {}
        for name, pool in [("original", base), ("initial", initial_rows(base)), ("extended", rows)]:
            ids = {r.id for r in pool}
            recalls = dict(pilot=[], challenge=[])
            rejected = false_reject = 0
            for c in cases:
                q = c["question"]
                bm = svc._retrieve_bm25(q, 16, pool)
                vec = [r for r in dense(q, len(rows)) if r.chunk_id in ids][:16]
                hits = svc._fuse_and_rerank(q, vec, bm, 4)
                refused = extract_confidence_features(q, vec, bm, hits)["unsupportedExactLocalFact"]
                if not c.get("answerable", True):
                    rejected += int(refused)
                    continue
                false_reject += int(refused)
                gold = ({(g["source"], g["sourceIndex"]) for g in c["qrels"]} if "qrels" in c
                        else {tuple(k) for k in c["evidence"]})
                matched = len(gold.intersection(keys[h.chunk_id] for h in hits))
                recalls["pilot" if "qrels" in c else "challenge"].append(matched / len(gold))
            results[name] = {k: sum(v)/len(v) for k, v in recalls.items()} | dict(
                rejected=rejected, falseReject=false_reject)
        return results


if __name__ == "__main__":
    path = Path(sys.argv[1])
    results = evaluate(path)
    path.with_name("retention.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(results)
