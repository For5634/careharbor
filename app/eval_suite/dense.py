"""Bind local vector scores to ordered questions and exact chunk text."""
import hashlib
import json
import math
from pathlib import Path

from app.services.knowledge import SearchResult


def manifest(rows, cases):
    data = dict(documents=[r.content for r in rows], questions=[c["question"] for c in cases])
    data["fingerprint"] = hashlib.sha256(json.dumps(data).encode()).hexdigest()
    return data


def replay(path, rows, cases):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if manifest(rows, cases)["fingerprint"] != data["fingerprint"]:
        raise ValueError("stale dense scores")
    scores = data["scores"]
    if len(scores) != len(cases) or any(len(s) != len(rows) or not all(type(x) in (int, float) and math.isfinite(x) and abs(x) <= 1.00001 for x in s) for s in scores):
        raise ValueError("invalid dense scores")
    lookup = {c["question"]: s for c, s in zip(cases, scores)}

    def retrieve(query, k):
        hits = [SearchResult(r.id, r.source, r.content, 1/(1+max(0, 1-x)))
                for r, x in zip(rows, lookup[query])]
        return sorted(hits, key=lambda item: -item.score)[:k]
    return retrieve, f"{data['modelName']} @ {data['checkpoint']} ({data['encoding']})"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("target/rag_review"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--challenge", action="store_true")
    group.add_argument("--blind", action="store_true")
    group.add_argument("--extended", action="store_true")
    group.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    from .retrieval import ROOT, KnowledgeChunk, load_dataset, sandbox
    with sandbox("custom") as (_, db, _):
        rows = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        _, cases, _ = load_dataset(ROOT.parent / "rag_eval/careharbor-rag-eval.json")
        if args.regression:
            from .blind import initial_rows, candidate_rows
            from .challenge import load_cases
            cases = [c for c in cases if c["split"] == "test"] + load_cases(rows)
            rows = candidate_rows(initial_rows(rows))
        if args.challenge:
            from .challenge import load_cases
            cases = load_cases(rows)
        if args.blind or args.extended:
            from .blind import initial_rows
            rows = initial_rows(rows)
        if args.extended:
            from .blind import candidate_rows
            rows = candidate_rows(rows)
        if args.blind or args.extended:
            cases = json.loads((ROOT / "datasets/blind_queries.json").read_text(encoding="utf8"))
        out = args.output
        out.mkdir(exist_ok=True, parents=True)
        (out / "manifest.json").write_text(json.dumps(manifest(rows, cases)), encoding="utf8")
