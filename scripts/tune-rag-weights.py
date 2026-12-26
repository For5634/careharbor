from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.bootstrap import create_schema, seed_data
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models.entities import KnowledgeChunk
from app.rag_eval.runner import (
    build_chunk_lookup,
    evaluate_retrieved,
    load_dataset,
    summarize,
    validate_ground_truth,
)
from app.services.knowledge import KnowledgeService, reciprocal_rank_fusion


DEFAULT_VECTOR_WEIGHTS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune weighted RRF on generated development cases and evaluate once on curated holdout cases."
    )
    parser.add_argument(
        "--vector-weights",
        default=",".join(str(value) for value in DEFAULT_VECTOR_WEIGHTS),
        help="Comma-separated vector weights; BM25 weight is 1-vector_weight.",
    )
    parser.add_argument("--output", default="target/rag-weight-sweep.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights = sorted({float(value.strip()) for value in args.vector_weights.split(",")})
    if not weights or any(value < 0.0 or value > 1.0 for value in weights):
        raise ValueError("vector weights must be between 0 and 1")

    settings = get_settings()
    create_schema()
    db = SessionLocal()
    try:
        seed_data(db)
        service = KnowledgeService(db, settings)
        if not service.vector_store.can_embed:
            raise RuntimeError(service.vector_store.error or "vector retrieval is unavailable")

        dataset_path = Path(settings.rag_eval_dataset)
        _, cases, _ = load_dataset(dataset_path)
        chunk_lookup = build_chunk_lookup(service)
        validate_ground_truth(cases, chunk_lookup)
        top_k = settings.knowledge_top_k
        candidate_k = service._candidate_k(top_k)
        # Build both recall routes once per query. Each weight is then evaluated
        # against exactly the same candidates, without repeated embedding calls.
        route_rows: list[tuple[dict, list, list]] = []
        all_chunks = service.db.query(KnowledgeChunk).all()
        for case in cases:
            query = case["question"]
            vector_results = service._retrieve_vector(query, candidate_k)
            bm25_results = service._retrieve_bm25(query, candidate_k, all_chunks)
            route_rows.append((case, vector_results, bm25_results))

        results_by_weight: dict[float, list[dict]] = {weight: [] for weight in weights}
        for case, vector_results, bm25_results in route_rows:
            for vector_weight in weights:
                bm25_weight = 1.0 - vector_weight
                fused = reciprocal_rank_fusion(
                    [(vector_results, vector_weight), (bm25_results, bm25_weight)],
                    rrf_k=settings.knowledge_rrf_k,
                )[:candidate_k]
                ranked = service._rerank(case["question"], fused, top_k)
                retrieved = service._expand_best(ranked, top_k) if ranked else []
                results_by_weight[vector_weight].append(
                    evaluate_retrieved(retrieved, case, top_k, chunk_lookup)
                )

        development_indexes = [
            index for index, case in enumerate(cases) if case.get("split") == "development"
        ]
        holdout_indexes = [
            index for index, case in enumerate(cases) if case.get("split") == "test"
        ]
        evaluations = []
        for weight in weights:
            results = results_by_weight[weight]
            development = summarize([results[index] for index in development_indexes], top_k)
            holdout = summarize([results[index] for index in holdout_indexes], top_k)
            evaluations.append(
                {
                    "vectorWeight": weight,
                    "bm25Weight": 1.0 - weight,
                    "development": development,
                    "holdout": holdout,
                }
            )

        hybrid_candidates = [item for item in evaluations if item["vectorWeight"] > 0.0]
        selected = max(
            hybrid_candidates,
            key=lambda item: (
                item["development"]["recallAtK"],
                item["development"]["mrr"],
                item["development"]["ndcgAtK"],
            ),
        )
        baseline = next((item for item in evaluations if item["vectorWeight"] == 0.0), None)
        development_gate = None
        holdout_gate = None
        release_gate = None
        selected_adaptive = None
        adaptive_candidate_count = 0
        if baseline is not None:
            required_metrics = ["recallAtK", "mrr", "ndcgAtK"]
            tolerance = max(0.0, settings.rag_eval_max_regression)
            development_gate = all(
                selected["development"][metric] >= baseline["development"][metric] - tolerance
                for metric in required_metrics
            )
            holdout_gate = all(
                selected["holdout"][metric] >= baseline["holdout"][metric] - tolerance
                for metric in required_metrics
            )
            release_gate = development_gate and holdout_gate

            # A fixed vector weight can displace strong lexical matches. Tune a
            # corpus-specific BM25 confidence threshold on development data so
            # semantic RRF is used as a rescue path only for weaker lexical hits.
            development_scores = sorted(
                route_rows[index][2][0].score if route_rows[index][2] else 0.0
                for index in development_indexes
            )
            quantiles = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
            thresholds = sorted(
                {
                    development_scores[
                        max(0, min(len(development_scores) - 1, int(len(development_scores) * value) - 1))
                    ]
                    for value in quantiles
                }
            ) if development_scores else []
            adaptive_candidates = []
            for weight in [value for value in weights if value > 0.0]:
                for threshold in thresholds:
                    adaptive_results = [
                        results_by_weight[weight][index]
                        if (route_rows[index][2][0].score if route_rows[index][2] else 0.0) <= threshold
                        else results_by_weight[0.0][index]
                        for index in range(len(cases))
                    ]
                    development = summarize(
                        [adaptive_results[index] for index in development_indexes],
                        top_k,
                    )
                    development_passed = all(
                        development[metric] >= baseline["development"][metric] - tolerance
                        for metric in required_metrics
                    )
                    if not development_passed:
                        continue
                    holdout = summarize([adaptive_results[index] for index in holdout_indexes], top_k)
                    holdout_passed = all(
                        holdout[metric] >= baseline["holdout"][metric] - tolerance
                        for metric in required_metrics
                    )
                    adaptive_candidates.append(
                        {
                            "vectorWeightWhenLowConfidence": weight,
                            "bm25WeightWhenLowConfidence": 1.0 - weight,
                            "bm25TopScoreThreshold": threshold,
                            "developmentRouted": sum(
                                1
                                for index in development_indexes
                                if (route_rows[index][2][0].score if route_rows[index][2] else 0.0) <= threshold
                            ),
                            "holdoutRouted": sum(
                                1
                                for index in holdout_indexes
                                if (route_rows[index][2][0].score if route_rows[index][2] else 0.0) <= threshold
                            ),
                            "development": development,
                            "holdout": holdout,
                            "developmentPassed": True,
                            "holdoutPassed": holdout_passed,
                            "releasePassed": holdout_passed,
                        }
                    )
            adaptive_candidate_count = len(adaptive_candidates)
            if adaptive_candidates:
                # Select only on development metrics; holdout remains a genuine
                # one-time release check and never participates in model choice.
                selected_adaptive = max(
                    adaptive_candidates,
                    key=lambda item: (
                        item["development"]["precisionAtK"],
                        item["development"]["mrr"],
                        item["development"]["ndcgAtK"],
                        item["developmentRouted"],
                    ),
                )

        report = {
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "dataset": settings.rag_eval_dataset,
            "split": {
                "development": "scenario-grouped synthetic-pilot development split",
                "developmentCases": len(development_indexes),
                "holdout": "scenario-grouped synthetic-pilot test split",
                "holdoutCases": len(holdout_indexes),
            },
            "embeddingProvider": service.vector_store.provider,
            "embeddingModel": service.vector_store.model,
            "embeddingFingerprint": service.vector_store.fingerprint,
            "selectedByDevelopment": selected,
            "bm25Baseline": baseline,
            "qualityGate": {
                "maxRegression": max(0.0, settings.rag_eval_max_regression),
                "requiredMetrics": ["recallAtK", "mrr", "ndcgAtK"],
                "developmentPassed": development_gate,
                "holdoutPassed": holdout_gate,
                "releasePassed": release_gate,
            },
            "adaptivePolicy": {
                "validDevelopmentCandidates": adaptive_candidate_count,
                "selected": selected_adaptive,
                "releasePassed": selected_adaptive["releasePassed"] if selected_adaptive else False,
            },
            "releaseGatePassed": bool(
                release_gate or (selected_adaptive and selected_adaptive["releasePassed"])
            ),
            # Kept for report consumers created before the complete release gate.
            "holdoutGatePassed": holdout_gate,
            "evaluations": evaluations,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["releaseGatePassed"] else 2
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
