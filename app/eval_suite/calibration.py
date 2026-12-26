"""Offline decision analysis only. Never install replay models in the service."""
import argparse
import json
import runpy
from pathlib import Path

from app.services.retrieval_confidence import extract_confidence_features
from .dense import replay
from .retrieval import (ROOT, KnowledgeChunk, KnowledgeService, build_chunk_lookup,
                        evaluate_retrieved, load_dataset, sandbox, validate_ground_truth)


def evaluate(path, initial=False):
    calibration = runpy.run_path(str(ROOT.parents[1] / "scripts/calibrate-rag-confidence.py"))
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        _, cases, _ = load_dataset(ROOT.parent / "rag_eval/careharbor-rag-eval.json")
        lookup = build_chunk_lookup(svc)
        validate_ground_truth(cases, lookup)
        corpus = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        if initial:
            from .blind import initial_rows
            corpus = initial_rows(corpus)
            for r in corpus:
                if r not in db:
                    db.add(r)
            db.flush()
            lookup = build_chunk_lookup(svc)
        dense, label = replay(path, corpus, cases)
        records = []
        for case in cases:
            q = case["question"]
            bm, vec = svc._retrieve_bm25(q, 16, corpus), dense(q, 16)
            hits = svc._fuse_and_rerank(q, vec, bm, 4)
            records.append(dict(id=case["id"], split=case["split"], answerable=case["answerable"],
                                reliable=bool(evaluate_retrieved(hits, case, 4, lookup)["hit"]),
                                hasCandidates=bool(hits), features=extract_confidence_features(q, vec, bm, hits)))
        dev = [r for r in records if r["split"] == "development"]
        test = [r for r in records if r["split"] == "test"]
        model = calibration["fit_logistic"](dev)
        predict = calibration["predict_rows"]
        threshold, training = calibration["choose_threshold"](dev, predict(dev, model))
        metrics = calibration["decision_metrics"](test, predict(test, model), threshold)
        return dict(offlineOnly=True, vector=label, reliability="any annotated hit at 4",
                    corpus=svc.corpus_fingerprint(), development=training, test=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dense_scores", type=Path)
    parser.add_argument("--initial", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.dense_scores, args.initial)
    args.dense_scores.with_name("offline-calibration.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["test"])
