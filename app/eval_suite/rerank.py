"""Freeze the retrieval stage before evaluating cross-encoder ordering."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from app.services.retrieval_confidence import extract_confidence_features
from .selection import (KnowledgeService, SearchResult, candidates, inputs, key, matrix,
                        read, sandbox, select, validation_labels)

OUT = Path("target/next")
WEIGHTS = "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def shortlist(first, routes, k=16):
    """Retain incumbent evidence. Fill the fixed budget in round-robin order."""
    chosen = dict.fromkeys(first)
    for pos in range(max(map(len, routes), default=0)):
        if len(chosen) >= k:
            break
        for route in routes:
            if pos < len(route):
                chosen.setdefault(route[pos], None)
    return list(chosen)[:k]


def prepare():
    requests, judgments, docs = [], {}, {}
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        for fresh in (False, True):
            base, rows, batches, groups, data = inputs(db, fresh)
            if fresh:
                groups = validation_labels(rows, batches["holdout"])
            split = "holdout" if fresh else "comparison"
            values, _ = matrix(Path("target/selection") / split / "bge.json", data)
            keys = {r.id: key(r) for r in rows}
            docs.update({key(r): r.content for r in rows})
            for batch, cases in batches.items():
                for idx, c in enumerate(cases, 1):
                    cid = c.get("id", str(idx))
                    uid = f"{batch}/{cid}"
                    q = c["question"]
                    orig, _, dense, sims, ids, bm = candidates(svc, q, rows, base, values[q])
                    current = select(orig, dense, sims, ids)
                    views = sorted(dense, key=lambda h: -sims[h.chunk_id][1])
                    def names(hits):
                        return [keys[h.chunk_id] for h in hits]
                    pool = shortlist(names(current), [names(dense), names(bm), names(views)])
                    if len(current) != 4 or names(current) != pool[:4]:
                        raise ValueError("incomplete baseline, cannot compare rankings")
                    if batch in ("known", "holdout"):
                        needs = groups[cid]
                    elif batch == "challenge":
                        needs = [[f"{s}#{i}"] for s, i in c["evidence"]]
                    else:
                        needs = [[f"{g['source']}#{g['sourceIndex']}"] for g in c["qrels"]]
                    judgments[uid] = dict(batch=batch, needs=needs,
                                          answerable=c.get("answerable", True))
                    requests.append(dict(uid=uid, query=q, pool=pool, dense=names(dense)[:16]))
    job = dict(documents=docs, requests=requests)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf8")
    (OUT / "judgments.json").write_text(json.dumps(dict(job=digest(job), labels=judgments),
                                                   ensure_ascii=False), encoding="utf8")


def orders(pool, logits=None, dense=()):
    result = {"selected": pool[:4]}
    if logits is not None:
        if len(logits) != len(pool) or any(type(v) not in (int, float) or not math.isfinite(v) for v in logits):
            raise ValueError("invalid reranker output")
        ranked = [k for _, k in sorted(zip(logits, pool), key=lambda p: -p[0])]
        result["cross"] = ranked[:4]
        result["protected"] = list(dict.fromkeys(pool[:2] + ranked))[:4]
        # Exploratory: require independent dense top-4 support before replacing
        # at most one of slots 3 and 4. Preserve incumbents on ties.
        consensus = pool[:4]
        if ranked[0] not in consensus and ranked[0] in dense[:4] and max(logits) > max(logits[:4]):
            worst = 3 if logits[3] <= logits[2] else 2
            consensus[worst] = ranked[0]
        result["consensus"] = consensus
    return result


def evaluate(job, labels, scores=None):
    docs = job["documents"]
    rows = job["requests"]
    ids = {r["uid"] for r in rows}
    if labels["job"] != digest(job) or len(ids) != len(rows) or ids != set(labels["labels"]):
        raise ValueError("job and labels disagree")
    if scores is not None and (scores["job"] != digest(job) or scores["model"] != WEIGHTS
                               or set(scores["scores"]) != ids):
        raise ValueError("stale cross-encoder scores")
    detail, report = {}, {}
    for row in rows:
        uid, pool = row["uid"], row["pool"]
        if len(pool) != 16 or len(set(pool)) != 16 or not set(pool) <= docs.keys():
            raise ValueError("invalid shortlist")
        gold = labels["labels"][uid]
        needs = gold["needs"]
        if (not isinstance(needs, list) or bool(needs) != gold["answerable"]
                or any(not isinstance(g, list) or not set(g) <= docs.keys() for g in needs)):
            raise ValueError("invalid needs or answerability")
        batch = gold["batch"]
        def count(ranks):
            return sum(bool(set(g).intersection(ranks)) for g in needs)
        item = dict(total=len(needs), available=count(docs), pool=count(pool),
                    dense=count(row["dense"]), answerable=gold["answerable"], routes={})
        for route, ranking in orders(pool, scores["scores"][uid] if scores else None, row["dense"]).items():
            hits = [SearchResult(i, k, docs[k], 1.) for i, k in enumerate(ranking)]
            refused = bool(extract_confidence_features(row["query"], [], [], hits)["unsupportedExactLocalFact"])
            item["routes"][route] = dict(found=count(ranking), refused=refused,
                                         effective=0 if refused else count(ranking), top4=ranking)
        detail.setdefault(batch, {})[uid] = item
    for batch, items in detail.items():
        valid = [x for x in items.values() if x["answerable"]]
        totals = {k: sum(x[k] for x in valid) for k in ("available", "total", "pool", "dense")}
        totals["answerableCases"] = len(valid)
        totals["unanswerableCases"] = len(items) - len(valid)
        totals["routes"] = {}
        for route in next(iter(items.values()))["routes"]:
            selected = [x["routes"][route] for x in valid]
            totals["routes"][route] = dict(
                found=sum(x["found"] for x in selected), effective=sum(x["effective"] for x in selected),
                macroRecall=mean(x["routes"][route]["effective"]/x["total"] for x in valid) if valid else None,
                complete=sum(x["routes"][route]["effective"] == x["total"] for x in valid),
                refused=sum(x["refused"] for x in selected),
                unansweredCorrect=sum(x["routes"][route]["refused"] for x in items.values() if not x["answerable"]),
                improved=[k for k,v in items.items() if v["routes"][route]["effective"] > v["routes"]["selected"]["effective"]],
                regressed=[k for k,v in items.items() if v["routes"][route]["effective"] < v["routes"]["selected"]["effective"]])
        report[batch] = totals
    return dict(job=digest(job), labelsSHA256=digest(labels), model=WEIGHTS if scores else None, summary=report, detail=detail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    scores = None if args.prepare else read(OUT / "scores.json")
    report = evaluate(read(OUT / "job.json"), read(OUT / "judgments.json"), scores)
    name = "ceiling" if args.prepare else "cross"
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
