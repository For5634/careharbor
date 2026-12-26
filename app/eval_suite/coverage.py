"""Offline coverage experiment. No candidate is registered with the service."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from .selection import (ROOT, KnowledgeChunk, KnowledgeService, candidates, inputs, key, manifest,
                        matrix, read, sandbox, select, validation_labels, extract_confidence_features)

DEST = Path("target/coverage")
PACK = ROOT / "candidate/coverage.json"
FRESH = ROOT / "datasets/unseen.json"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def pack_rows(pack, start):
    rows = []
    for idx, entry in enumerate(pack):
        if (entry["key"] != f"support-v2.md#{idx}" or entry["status"] != "pending"
                or not entry["reviewer"].strip() or len(set(entry["views"])) != 2
                or not entry["sources"] or not all(url.startswith("https://") for url in entry["sources"])):
            raise ValueError("bad coverage entry")
        content = f"## {entry['title']} {entry['body']}"
        if not entry["body"].strip() or len(content) > 512:
            raise ValueError("invalid passage")
        rows.append(KnowledgeChunk(id=start+idx, source="support-v2.md", source_index=idx, content=content))
    return rows


def clauses(query):
    # Preserve the whole question. Only substantial parts earn an extra query.
    parts = [part.strip() for part in re.split(r"[。！？?!；;]|另外|同时|还有个问题", query[:512])]
    parts = list(dict.fromkeys(p for p in parts if len(p) >= 7))
    return parts[:3] if len(parts) > 1 else []


def prepare(db):
    base, old, batches, known, _ = inputs(db, False)
    _, _, previous, _, _ = inputs(db, True)
    batches.update(previous)
    fresh = read(FRESH)
    used = {c["question"] for cases in batches.values() for c in cases}
    if len({c["question"] for c in fresh}) != len(fresh) or used.intersection(c["question"] for c in fresh):
        raise ValueError("duplicate question")
    batches["unseen"] = fresh
    if len(fresh) != 40 or len(set(c["id"] for c in fresh)) != len(fresh):
        raise ValueError("expected 40 unique unseen ids")
    pack = read(PACK)
    rows = old + pack_rows(pack, max(r.id for r in old)+1)
    views = read(ROOT / "candidate/views.json")
    views.update({e["key"]:e["views"] for e in pack})
    docs = rows + [SimpleNamespace(content=v) for r in rows for v in views[key(r)]]
    questions = list(dict.fromkeys(s for cases in batches.values() for c in cases
                                  for s in [c["question"], *clauses(c["question"])]))
    return base, old, rows, batches, known, manifest(docs, [{"question":s} for s in questions])


def subset(values, n, total):
    return values[:n] + values[total:total+2*n]


def allocate(incumbent, rows, split_scores):
    """One incremental slot for the clause least represented by incumbent hits."""
    if not split_scores or len(incumbent) < 4:
        return incumbent
    n = len(rows)
    indices = {r.id:i for i,r in enumerate(rows)}
    original = [indices[h.chunk_id] for h in incumbent]
    similarities = [[.4 * v[i] + .6 * max(v[n+2*i:n+2*i+2]) for i in range(n)]
                    for v in split_scores]
    def utility(order):
        return sum(max(s[i] for i in order) for s in similarities)
    best, gain = original, .03
    baseline = utility(original)
    for s in similarities:
        winner = max(range(n), key=s.__getitem__)
        if winner in original:
            continue
        for slot in (3, 2):
            trial = original.copy()
            trial[slot] = winner
            delta = utility(trial)-baseline
            if delta > gain:
                best, gain = trial, delta
    if best == original:
        return incumbent
    from app.services.knowledge import SearchResult
    return [hit if i == j else SearchResult(rows[j].id, rows[j].source, rows[j].content, 0.)
            for i,j,hit in zip(original,best,incumbent)]


def prepare_only():
    with sandbox("custom") as (_, db, _):
        data = prepare(db)[-1]
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "manifest.json").write_text(json.dumps(data), encoding="utf8")
    print(len(data["questions"]), len(data["documents"]))


def annotations(old, rows, batches, known):
    metadata = read(ROOT / "datasets/coverage_labels.json")
    if digest(read(PACK)) != metadata["packSHA256"] or digest(read(FRESH)) != metadata["unseenSHA256"]:
        raise ValueError("stale supplemental evidence")
    universe = {key(r) for r in rows}
    fresh = metadata["groups"]
    if set(fresh) != {c["id"] for c in batches["unseen"]}:
        raise ValueError("invalid question set")
    original = validation_labels(old, batches["holdout"])
    additions = metadata["additions"]
    if set(original) != set(additions):
        raise ValueError("incomplete supplement")
    extra_keys = universe - {key(r) for r in old}
    merged = {}
    for cid, groups in original.items():
        if len(groups) != len(additions[cid]) or any(not set(g) <= extra_keys for g in additions[cid]):
            raise ValueError("invalid additional evidence")
        merged[cid] = [prev + more for prev, more in zip(groups, additions[cid])]
    for groups in [*merged.values(), *fresh.values()]:
        if not groups or any(not isinstance(g, list) or len(set(g)) != len(g) or not set(g) <= universe
                             for g in groups):
            raise ValueError("unknown passage")
    return {"holdout":merged, "unseen":fresh, "known":known}


def evaluate():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        base, old, rows, batches, known, data = prepare(db)
        annotations_by_batch = annotations(old, rows, batches, known)
        values, model = matrix(DEST / "bge.json", data)
        keys = {r.id:key(r) for r in rows}
        results = {}
        for name, cases in batches.items():
            routes = {k:{} for k in ("selected57", "selected73", "allocated73")}
            for i, c in enumerate(cases):
                q, cid = c["question"], c.get("id", str(i+1))
                x = values[q]
                prev = subset(x, len(old), len(rows))
                before, _, dense, sims, ids, bm = candidates(svc,q,old,base,prev)
                selected = select(before,dense,sims,ids)
                features = extract_confidence_features(q,dense[:16],bm,selected)
                routes["selected57"][cid] = (selected,features)
                before, _, dense, sims, ids, bm = candidates(svc,q,rows,base,x)
                selected = select(before,dense,sims,ids)
                adjusted = allocate(selected,rows,[values[s] for s in clauses(q)])
                for route,hits in [("selected73",selected),("allocated73",adjusted)]:
                    routes[route][cid] = (hits,extract_confidence_features(q,dense[:16],bm,hits))
            results[name] = {}
            for route, records in routes.items():
                available = {key(r) for r in (old if route=="selected57" else rows)}
                details = {}
                for i,c in enumerate(cases):
                    cid = c.get("id",str(i+1))
                    hits, features = records[cid]
                    ranked = [keys[h.chunk_id] for h in hits]
                    refused = bool(features["unsupportedExactLocalFact"])
                    if name in annotations_by_batch:
                        needs = annotations_by_batch[name][cid]
                    elif name == "pilot":
                        needs = [[f"{g['source']}#{g['sourceIndex']}"] for g in c["qrels"]]
                    else:
                        needs = [[f"{s}#{j}"] for s,j in c["evidence"]]
                    raw = sum(bool(set(ranked).intersection(g)) for g in needs)
                    details[cid] = dict(ranked=ranked,refused=refused,raw=raw,hits=0 if refused else raw,
                                        split=bool(clauses(c["question"])), needs=len(needs),absent=sum(not available.intersection(g) for g in needs))
                valid = [r for r in details.values() if r["needs"]]
                totals = {k:sum(r[k] for r in valid) for k in ("needs","absent","hits","raw","refused")}
                totals.update(complete=sum(r["hits"]==r["needs"] for r in valid),
                              macro=sum(r["hits"]/r["needs"] for r in valid)/len(valid),
                              refusedUnknown=sum(r["refused"] for r in details.values() if not r["needs"]))
                totals["availableRecall"] = totals["hits"]/max(1,totals["needs"]-totals["absent"])
                for state, subset_rows in (
                    ("absent", [r for r in valid if r["needs"]==r["absent"]]),
                    ("partial", [r for r in valid if 0<r["absent"]<r["needs"]]),
                    ("covered", [r for r in valid if not r["absent"]])):
                    totals[state+"Questions"] = len(subset_rows)
                    totals[state+"Refused"] = sum(r["refused"] for r in subset_rows)
                if route == "allocated73":
                    previous = results[name]["selected73"]["details"]
                    multi = [r for r in valid if r["needs"] > 1]
                    totals.update(multi=len(multi), splitMulti=sum(r["split"] for r in multi),
                                  changed=sum(previous[k]["ranked"] != v["ranked"] for k,v in details.items()),
                                  improved=[k for k,v in details.items() if v["hits"]>previous[k]["hits"]],
                                  lost=[k for k,v in details.items() if v["hits"]<previous[k]["hits"]])
                results[name][route] = dict(metrics=totals,details=details)
                print(name,route,totals)
        return dict(embedding=model, fingerprint=data["fingerprint"],pack=digest(read(PACK)),
                    labels=digest(annotations_by_batch), results=results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        prepare_only()
    else:
        report = evaluate()
        (DEST / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
