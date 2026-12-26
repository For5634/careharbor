"""Sealed question set, with OR within each evidence group and AND across groups."""
import argparse
import hashlib
import json
from pathlib import Path

from .dense import replay
from .retrieval import KnowledgeChunk, KnowledgeService, ROOT, sandbox, vectorizer


def initial_rows(rows):
    """Reproduce the first expansion without seeding unreviewed material."""
    from app.chunking import chunk_text
    extra = []
    for path in sorted((ROOT / "candidate/initial").glob("*.md")):
        start = sum(r.source == path.name for r in rows)
        for i, text in enumerate(chunk_text(path.read_text(encoding="utf8"), 512, 64)):
            extra.append(KnowledgeChunk(id=len(rows)+len(extra)+1, source=path.name,
                                        source_index=start+i, content=text))
    return sorted(rows + extra, key=lambda r: (r.source, r.source_index))


def candidate_rows(rows):
    from app.chunking import chunk_text
    source = ROOT / "candidate/campus-support.md"
    offset = max(r.id for r in rows) + 1
    return rows + [KnowledgeChunk(id=offset+i, source=source.name, source_index=i, content=text)
                   for i, text in enumerate(chunk_text(source.read_text(encoding="utf8"), 512, 64))]


def load(rows, extended=False):
    path = ROOT / "datasets/blind_queries.json"
    labels = json.loads((ROOT / "datasets/blind_labels.json").read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != labels["queriesSHA256"]:
        raise ValueError("question set changed")
    cases = json.loads(path.read_bytes())
    hashes = {f"{r.source}#{r.source_index}": hashlib.sha256(r.content.encode()).hexdigest() for r in rows}
    if extended:
        supplement = json.loads((ROOT / "datasets/extended_labels.json").read_text(encoding="utf8"))
        for key, groups in labels["groups"].items():
            additions = supplement["groups"][key]
            if len(groups) != len(additions) or any([k for k in new if k in labels["hashes"]] != old
                                                    for old, new in zip(groups, additions)):
                raise ValueError("original evidence changed")
        labels["groups"] = supplement["groups"]
        labels["hashes"].update(supplement["hashes"])
    if hashes != labels["hashes"]:
        raise ValueError("review blind labels after corpus change")
    groups = labels["groups"]
    if len(cases) != len(groups) or {c["id"] for c in cases} != set(groups):
        raise ValueError("missing labels")
    # [] is an explicitly unanswerable need, retained in the end-to-end denominator.
    if any(not gs or any(not isinstance(g, list) or len(set(g)) != len(g)
                         or not set(g) <= hashes.keys() for g in gs) for gs in groups.values()):
        raise ValueError("invalid evidence group")
    return cases, groups, set(labels["baseline"])


def score(groups, rankings, universe):
    details = {}
    for key, needs in groups.items():
        hits = rankings[key]
        states = ["absent" if not universe.intersection(g) else
                  "found" if set(hits[:4]).intersection(g) else "miss" for g in needs]
        details[key] = dict(top4=hits[:4], states=states)
    states = [s for r in details.values() for s in r["states"]]
    found, miss = states.count("found"), states.count("miss")
    return dict(needs=len(states), found=found, missingInCorpus=states.count("absent"),
                missedInRanking=miss, recallAvailable=found/max(1, found+miss),
                endToEnd=found/len(states), complete=sum(set(x["states"]) == {"found"}
                for x in details.values()), details=details)


def benchmark(path=None, extended=False):
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        rows = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        rows = initial_rows(rows)
        if extended:
            rows = candidate_rows(rows)
        cases, groups, baseline = load(rows, extended)
        keys = {r.id: f"{r.source}#{r.source_index}" for r in rows}
        all_dense, label = replay(path, rows, cases) if path else (None, "TF-IDF proxy")
        results = {}
        pools = [("extended57", set(keys.values()))] if extended else [("default31", baseline), ("initial41", set(keys.values()))]
        for name, universe in pools:
            pool = [r for r in rows if keys[r.id] in universe]
            dense = all_dense or vectorizer(pool)
            routes = {"bm25": {}, "hybrid": {}, "facets": {}}
            for case in cases:
                q = case["question"]
                bm = svc._retrieve_bm25(q, 16, pool)
                vec = [v for v in dense(q, len(rows)) if keys[v.chunk_id] in universe][:16]
                routes["bm25"][case["id"]] = [keys[x.chunk_id] for x in bm[:4]]
                for route in ("hybrid", "facets"):
                    settings.knowledge_facet_rerank_enabled = route == "facets"
                    hits = svc._fuse_and_rerank(q, vec, bm, 4)
                    routes[route][case["id"]] = [keys[x.chunk_id] for x in hits]
            results[name] = {k: score(groups, ranks, universe) for k, ranks in routes.items()}
        return dict(model=label, cases=len(cases), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-scores", type=Path)
    parser.add_argument("--output", type=Path, default=Path("target/independent/blind"))
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    result = benchmark(args.dense_scores, args.extended)
    args.output.mkdir(parents=True, exist_ok=True)
    output = "dense.json" if args.dense_scores else "proxy.json"
    if args.extended:
        output = "extended-" + output
    (args.output / output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for name, routes in result["results"].items():
        for route, metrics in routes.items():
            print(name, route, {k: v for k, v in metrics.items() if k != "details"})
