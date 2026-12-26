"""Offline comparison of candidate admission policies. No model or corpus writes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from app.services.retrieval_confidence import extract_confidence_features
from .blind import candidate_rows, initial_rows, load, score
from .challenge import load_cases
from .dense import manifest
from .retrieval import KnowledgeChunk, KnowledgeService, ROOT, load_dataset, sandbox, SearchResult


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def key(r):
    return f"{r.source}#{r.source_index}"


def inputs(db, holdout):
    base = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
    rows = candidate_rows(initial_rows(base))
    known, groups, _ = load(rows, True)
    _, pilot, _ = load_dataset(ROOT.parent / "rag_eval/careharbor-rag-eval.json")
    challenge = load_cases(base)
    if holdout:
        cases = read(ROOT / "datasets/holdout.json")
        seen = {c["question"] for c in pilot + challenge + known}
        if seen.intersection(c["question"] for c in cases):
            raise ValueError("overlap with existing questions")
        batches = {"holdout": cases}
    else:
        batches = {"pilot": [c for c in pilot if c["split"] == "test"],
                   "challenge": challenge, "known": known}
    views = read(ROOT / "candidate/views.json")
    if set(views) != {key(r) for r in rows} or any(
            not isinstance(v, list) or len(v) != 2 or any(not isinstance(s, str) or not s.strip()
                                                         for s in v) for v in views.values()):
        raise ValueError("invalid retrieval views")
    documents = rows + [SimpleNamespace(content=text) for r in rows for text in views[key(r)]]
    cases = [c for batch in batches.values() for c in batch]
    if len({c["question"] for c in cases}) != len(cases):
        raise ValueError("duplicate queries")
    return base, rows, batches, groups, manifest(documents, cases)


def validation_labels(rows, cases):
    file = ROOT / "datasets/holdout_labels.json"
    metadata = read(file)
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    if metadata["questionDigest"] != digest:
        raise ValueError("holdout questions changed")
    hashes = {key(r): hashlib.sha256(r.content.encode()).hexdigest() for r in rows}
    groups = metadata["groups"]
    if hashes != metadata["hashes"] or len(groups) != len(cases) or set(groups) != {c["id"] for c in cases}:
        raise ValueError("holdout labels need review")
    for needs in groups.values():
        if not isinstance(needs, list) or not needs:
            raise ValueError("missing needs")
        # An empty list explicitly means no direct evidence in this corpus.
        for g in needs:
            if not isinstance(g, list) or len(set(g)) != len(g) or not set(g) <= hashes.keys():
                raise ValueError("invalid group")
    return groups


def matrix(path, data):
    replay = read(path)
    if replay["checkpoint"] != "7999e1d3359715c523056ef9478215996d62a620":
        raise ValueError("unsupported embedding checkpoint")
    if replay["fingerprint"] != data["fingerprint"]:
        raise ValueError("stale replay")
    scores = replay["scores"]
    if len(scores) != len(data["questions"]) or any(
            len(v) != len(data["documents"]) or
            any(type(x) not in (float, int) or not math.isfinite(x) or abs(x) > 1.00001 for x in v)
            for v in scores):
        raise ValueError("invalid score matrix")
    return dict(zip(data["questions"], scores)), replay["checkpoint"]


def candidates(svc, q, rows, base, values):
    n = len(rows)
    dense = sorted([SearchResult(r.id, r.source, r.content, 1/(2-min(1., v)))
                    for r, v in zip(rows, values[:n])], key=lambda h: -h.score)
    ids = {r.id for r in base}
    vec = [h for h in dense if h.chunk_id in ids][:16]
    bm = svc._retrieve_bm25(q, 16, base)
    original = svc._fuse_and_rerank(q, vec, bm, 4)
    full_bm = svc._retrieve_bm25(q, 16, rows)
    full = svc._fuse_and_rerank(q, dense[:16], full_bm, 4)
    sims = {r.id: (values[i], max(values[n+2*i:n+2*i+2])) for i, r in enumerate(rows)}
    return original, full, dense, sims, ids, full_bm


def evaluate(svc, base, rows, batches, groups, values):
    keys = {r.id: key(r) for r in rows}
    results = {}
    for name, cases in batches.items():
        routes = {}
        for i, case in enumerate(cases):
            q = case["question"]
            orig, full, dense, sims, ids, bm = candidates(svc, q, rows, base, values[q])
            for route, hits in {"base": orig, "expanded": full,
                                "noMargin": select(orig, dense, sims, ids, margin=0.),
                                "selected": select(orig, dense, sims, ids)}.items():
                record = routes.setdefault(route, {"ranks": {}, "refused": []})
                cid = case.get("id", str(i+1))
                record["ranks"][cid] = [keys[h.chunk_id] for h in hits]
                if extract_confidence_features(q, dense[:16], bm, hits)["unsupportedExactLocalFact"]:
                    record["refused"].append(cid)
        for route, rec in routes.items():
            if name in ("known", "holdout"):
                universe = set(keys.values()) if route != "base" else {key(r) for r in base}
                metrics = score(groups, rec["ranks"], universe)
                rec["metrics"] = {k:v for k,v in metrics.items() if k != "details"}
                rec["states"] = metrics["details"]
                effective = score(groups, {cid: [] if cid in rec["refused"] else hits
                                           for cid, hits in rec["ranks"].items()}, universe)
                rec["metrics"].update(afterGuard=effective["found"], afterGuardComplete=effective["complete"],
                                      refusals=len(rec["refused"]))
            else:
                recalls, effective = [], []
                rejected = false = 0
                for i, c in enumerate(cases):
                    cid = c.get("id", str(i+1))
                    if not c.get("answerable", True):
                        rejected += int(cid in rec["refused"])
                        continue
                    false += int(cid in rec["refused"])
                    gold = ({f"{g['source']}#{g['sourceIndex']}" for g in c["qrels"]} if "qrels" in c
                            else {f"{s}#{idx}" for s, idx in c["evidence"]})
                    recalls.append(len(gold.intersection(rec["ranks"][cid])) / len(gold))
                    effective.append(0 if cid in rec["refused"] else recalls[-1])
                rec["metrics"] = dict(afterGuard=mean(effective), recall=mean(recalls), complete=recalls.count(1),
                                      correctRefusals=rejected, falseRefusals=false)
        results[name] = routes
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    dest = Path("target/selection") / ("holdout" if args.holdout else "comparison")
    dest.mkdir(exist_ok=True, parents=True)
    with sandbox("custom") as (settings, db, _):
        base, rows, batches, groups, data = inputs(db, args.holdout)
        if args.prepare:
            (dest / "manifest.json").write_text(json.dumps(data), encoding="utf8")
            return
        values, checkpoint = matrix(dest / "bge.json", data)
        if args.holdout:
            groups = validation_labels(rows, batches["holdout"])
        results = evaluate(KnowledgeService(db, settings), base, rows, batches, groups, values)
        for name, routes in results.items():
            for policy, row in routes.items():
                print(name, policy, row["metrics"])
        report = dict(strategy="passage-views-v1", margin=.03, viewWeight=.6,
                      implementationSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      labelsSHA256=hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest(),
                      fingerprint=data["fingerprint"], checkpoint=checkpoint, results=results)
        (dest / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def select(orig, dense, sims, ids, *, margin=.03):
    """Use auxiliary questions only to admit passages, never as reply evidence.

    Cosine margin fixed on the prior 204 questions before opening the holdout.
    Keep the first two trusted hits; absent dense support means no replacement.
    """
    if not orig or not dense or not ids:
        return orig
    def relevance(k):
        doc, view = sims[k]
        return .4 * doc + .6 * view

    threshold = max(relevance(k) for k in ids) + margin
    ranked = sorted(dense, key=lambda h: -relevance(h.chunk_id))
    extra = [h for h in ranked[:4] if h.chunk_id not in ids and relevance(h.chunk_id) >= threshold][:2]
    if not extra:
        return orig
    keep = min(2, len(orig))
    return (orig[:keep] + extra + orig[keep:])[:4]


if __name__ == "__main__":
    main()
