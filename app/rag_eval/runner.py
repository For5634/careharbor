from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.core.bootstrap import create_schema, seed_data
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models.entities import KnowledgeChunk
from app.services.knowledge import KnowledgeService, SearchResult


RELEVANCE_THRESHOLD = 1
DEFAULT_CUTOFFS = (1, 4, 10)


def load_dataset(path: Path) -> tuple[dict, list[dict], bytes]:
    raw = path.read_bytes()
    document = json.loads(raw.decode("utf-8"))
    if isinstance(document, list):
        return {"schemaVersion": "1.0", "cases": document}, document, raw
    cases = document.get("cases")
    if not isinstance(cases, list):
        raise ValueError("RAG evaluation dataset must contain a cases array")
    return document, cases, raw


def chunk_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_chunk_lookup(service: KnowledgeService) -> dict[int, dict]:
    rows = service.db.query(KnowledgeChunk).all()
    return {
        row.id: {
            "source": row.source,
            "sourceIndex": row.source_index,
            "contentSha256": chunk_content_hash(row.content),
        }
        for row in rows
        if row.id is not None
    }


def validate_ground_truth(cases: list[dict], chunk_lookup: dict[int, dict]) -> dict:
    corpus = {
        (item["source"], item["sourceIndex"]): item["contentSha256"]
        for item in chunk_lookup.values()
    }
    ids: set[str] = set()
    questions: set[str] = set()
    judgments = 0
    for case in cases:
        case_id = case.get("id", "")
        question = case.get("question", "").strip()
        if not case_id or case_id in ids:
            raise ValueError(f"Missing or duplicate evaluation id: {case_id!r}")
        if not question or question in questions:
            raise ValueError(f"Missing or duplicate evaluation question in {case_id}")
        ids.add(case_id)
        questions.add(question)
        qrels = case.get("qrels")
        if not isinstance(qrels, list):
            raise ValueError(f"{case_id}: qrels must be a list")
        answerable = case.get("answerable")
        if not isinstance(answerable, bool):
            raise ValueError(f"{case_id}: answerable must be boolean")
        if answerable != bool(qrels):
            raise ValueError(f"{case_id}: answerable must match whether qrels are present")
        seen: set[tuple[str, int]] = set()
        for qrel in qrels:
            key = (qrel.get("source", ""), qrel.get("sourceIndex"))
            if key in seen:
                raise ValueError(f"{case_id}: duplicate qrel {key}")
            seen.add(key)
            grade = qrel.get("relevance")
            if grade not in {1, 2, 3}:
                raise ValueError(f"{case_id}: relevance must be 1, 2, or 3")
            current_hash = corpus.get(key)
            if current_hash is None:
                raise ValueError(f"{case_id}: labeled chunk does not exist: {key}")
            if qrel.get("contentSha256") != current_hash:
                raise ValueError(
                    f"{case_id}: labeled chunk changed: {key}; regenerate and re-review qrels"
                )
            judgments += 1
    return {
        "cases": len(cases),
        "answerableCases": sum(1 for case in cases if case["answerable"]),
        "unanswerableCases": sum(1 for case in cases if not case["answerable"]),
        "chunkJudgments": judgments,
    }


def evaluate() -> dict:
    settings = get_settings()
    create_schema()
    db = SessionLocal()
    try:
        seed_data(db)
        service = KnowledgeService(db, settings)
        dataset_path = Path(settings.rag_eval_dataset)
        dataset, cases, dataset_bytes = load_dataset(dataset_path)
        chunk_lookup = build_chunk_lookup(service)
        validation = validate_ground_truth(cases, chunk_lookup)
        primary_k = settings.knowledge_top_k
        cutoffs = tuple(sorted(set(DEFAULT_CUTOFFS + (primary_k,))))
        retrieval_depth = max(cutoffs)
        candidate_k = service._candidate_k(retrieval_depth)
        all_chunks = service.db.query(KnowledgeChunk).all()

        route_results: dict[str, list[dict]] = {
            "hybrid": [],
            "hybridCalibrated": [],
            "vectorOnly": [],
            "bm25Only": [],
            "bm25Fallback": [],
        }
        route_seconds = {key: 0.0 for key in route_results}
        retrieval_status_before = service.status()

        # Recall each route once per query. This avoids paying for a second
        # embedding request merely to expose the raw vector-only baseline.
        vector_queries = 0
        fused_queries = 0
        for case in cases:
            query = case["question"]
            started = time.perf_counter()
            vector = service._retrieve_vector(query, candidate_k)
            route_seconds["vectorOnly"] += time.perf_counter() - started

            started = time.perf_counter()
            bm25 = service._retrieve_bm25(query, candidate_k, all_chunks)
            route_seconds["bm25Only"] += time.perf_counter() - started

            started = time.perf_counter()
            vector_queries += int(bool(vector))
            fused_queries += int(bool(vector and bm25) and min(service._fusion_weights(vector, bm25)) > 0)
            hybrid_ranked = service._fuse_and_rerank(query, vector, bm25, retrieval_depth)
            hybrid = service._expand_best(hybrid_ranked, retrieval_depth) if hybrid_ranked else []
            route_seconds["hybrid"] += time.perf_counter() - started

            started = time.perf_counter()
            from app.services.retrieval_confidence import extract_confidence_features
            confidence_features = extract_confidence_features(query, vector, bm25, hybrid_ranked[:primary_k])
            confidence = None
            confidence_threshold = None
            confidence_reason = "confidence_disabled"
            confidence_accepted = bool(hybrid)
            if not hybrid:
                confidence_reason = "no_candidates"
            elif confidence_features["unsupportedExactLocalFact"]:
                confidence_accepted = False
                confidence_reason = "unsupported_exact_fact"
            elif settings.knowledge_confidence_enabled:
                calibration = service._load_confidence_calibration()
                if calibration is None:
                    confidence_accepted = not settings.knowledge_confidence_fail_closed
                    confidence_reason = "calibration_unavailable"
                else:
                    confidence = calibration.predict(confidence_features)
                    confidence_threshold = calibration.threshold
                    confidence_accepted = confidence >= calibration.threshold
                    confidence_reason = (
                        "accepted" if confidence_accepted else "below_confidence_threshold"
                    )
            calibrated = hybrid if confidence_accepted else []
            route_seconds["hybridCalibrated"] += time.perf_counter() - started

            started = time.perf_counter()
            fallback_ranked = service._fuse_and_rerank(query, [], bm25, retrieval_depth)
            fallback = service._expand_best(fallback_ranked, retrieval_depth) if fallback_ranked else []
            route_seconds["bm25Fallback"] += time.perf_counter() - started

            routes: dict[str, Iterable[SearchResult]] = {
                "hybrid": hybrid,
                "hybridCalibrated": calibrated,
                "vectorOnly": vector[:retrieval_depth],
                "bm25Only": bm25[:retrieval_depth],
                "bm25Fallback": fallback,
            }
            for name, retrieved in routes.items():
                evaluated = evaluate_retrieved(
                    list(retrieved), case, primary_k, chunk_lookup, cutoffs=cutoffs
                )
                if name == "hybridCalibrated":
                    evaluated["retrievalDecision"] = {
                        "accepted": confidence_accepted,
                        "confidence": confidence,
                        "threshold": confidence_threshold,
                        "reason": confidence_reason,
                        "features": confidence_features,
                    }
                route_results[name].append(evaluated)

        route_metrics = {
            name: summarize(results, primary_k, cutoffs) | {"pipelineSeconds": route_seconds[name]}
            for name, results in route_results.items()
        }
        metrics = route_metrics["hybrid"]
        baseline_metrics = route_metrics["bm25Fallback"]
        tolerance = max(0.0, settings.rag_eval_max_regression)
        comparable = ["recallAtK", "mrr", "ndcgAtK"]
        deltas = {key: metrics[key] - baseline_metrics[key] for key in comparable}
        test_metrics = {name: summarize([r for r in results if r["split"] == "test"], primary_k, cutoffs)
                        for name, results in route_results.items()}
        degraded = vector_queries != len(cases) or not fused_queries
        quality_gate_passed = not degraded and test_metrics["hybrid"]["answerableCases"] > 0 and all(
            test_metrics["hybrid"][key] - test_metrics[baseline][key] >= -tolerance
            for key in comparable for baseline in ("bm25Only", "bm25Fallback")
        )
        retrieval_status = service.status()
        report = {
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "dataset": settings.rag_eval_dataset,
            "datasetSchemaVersion": dataset.get("schemaVersion"),
            "datasetSha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "groundTruthValidation": validation,
            "relevancePolicy": dataset.get("metadata", {}).get("annotationRubric", {}),
            **metrics,
            "retrievalStatus": retrieval_status,
            "retrievalStatusBefore": retrieval_status_before,
            "routes": route_metrics,
            "testRoutes": test_metrics,
            "hybridDegraded": degraded,
            "vectorQueries": vector_queries,
            "fusedQueries": fused_queries,
            "calibratedRetrieval": route_metrics["hybridCalibrated"],
            "confidenceDecisionMetrics": summarize_confidence_decisions(
                route_results["hybridCalibrated"], route_results["hybrid"]
            ),
            "bm25Baseline": baseline_metrics,
            "hybridDeltaVsBm25": deltas,
            "qualityGate": {
                "passed": quality_gate_passed,
                "maxRegression": tolerance,
                "requiredMetrics": comparable,
                "note": "Answerable cases use exact chunk qrels; unanswerable cases are reported separately.",
            },
            "results": route_results["hybrid"],
        }
        output = Path(settings.rag_eval_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        db.close()


def evaluate_case(service: KnowledgeService, case: dict, top_k: int) -> dict:
    lookup = build_chunk_lookup(service)
    return evaluate_retrieved(service.retrieve(case["question"], top_k), case, top_k, lookup)


def qrel_key(source: str, source_index: int) -> tuple[str, int]:
    return source.lower(), int(source_index)


def evaluate_retrieved(
    retrieved: list[SearchResult],
    case: dict,
    top_k: int,
    chunk_lookup: dict[int, dict] | None = None,
    *,
    cutoffs: tuple[int, ...] | None = None,
) -> dict:
    chunk_lookup = chunk_lookup or {}
    grades = {
        qrel_key(qrel["source"], qrel["sourceIndex"]): int(qrel["relevance"])
        for qrel in case.get("qrels", [])
    }
    items = []
    for index, item in enumerate(retrieved, start=1):
        identity = chunk_lookup.get(item.chunk_id) if item.chunk_id is not None else None
        key = qrel_key(identity["source"], identity["sourceIndex"]) if identity else None
        grade = grades.get(key, 0) if key is not None else 0
        items.append(
            {
                "rank": index,
                "chunkId": item.chunk_id,
                "source": item.source,
                "sourceIndex": identity["sourceIndex"] if identity else None,
                "score": item.score,
                "relevance": grade,
                "relevant": grade >= RELEVANCE_THRESHOLD,
                "preview": " ".join(item.content.split())[:160],
            }
        )
    requested_cutoffs = tuple(sorted(set(cutoffs or (top_k,))))
    metrics_by_k = {
        str(k): case_metrics(items, grades, bool(case.get("answerable")), k)
        for k in requested_cutoffs
    }
    primary = metrics_by_k[str(top_k)]
    return {
        "id": case["id"],
        "scenarioId": case.get("scenarioId"),
        "question": case["question"],
        "origin": case.get("origin"),
        "split": case.get("split"),
        "answerable": bool(case.get("answerable")),
        "riskLevel": case.get("riskLevel"),
        "challengeTags": case.get("challengeTags", []),
        "qrels": case.get("qrels", []),
        "retrieved": items,
        "metricsByK": metrics_by_k,
        "hit": primary["hit"],
        "firstRelevantRank": primary["firstRelevantRank"],
        "recallAtK": primary["recallAtK"],
        "precisionAtK": primary["precisionAtK"],
        "reciprocalRank": primary["reciprocalRank"],
        "ndcgAtK": primary["ndcgAtK"],
        "averagePrecisionAtK": primary["averagePrecisionAtK"],
        "noAnswerCorrect": primary["noAnswerCorrect"],
    }


def case_metrics(items: list[dict], grades: dict[tuple[str, int], int], answerable: bool, k: int) -> dict:
    selected = items[:k]
    relevant_gold = len(grades)
    relevant_ranks = [index for index, item in enumerate(selected, start=1) if item["relevant"]]
    relevant_retrieved = len(relevant_ranks)
    first_rank = relevant_ranks[0] if relevant_ranks else 0
    if not answerable:
        return {
            "hit": False,
            "firstRelevantRank": 0,
            "recallAtK": None,
            "precisionAtK": 0.0,
            "reciprocalRank": None,
            "ndcgAtK": None,
            "averagePrecisionAtK": None,
            "noAnswerCorrect": len(selected) == 0,
        }
    average_precision = 0.0
    seen_relevant = 0
    for rank, item in enumerate(selected, start=1):
        if item["relevant"]:
            seen_relevant += 1
            average_precision += seen_relevant / rank
    average_precision /= max(1, relevant_gold)
    return {
        "hit": bool(first_rank),
        "firstRelevantRank": first_rank,
        "recallAtK": relevant_retrieved / max(1, relevant_gold),
        "precisionAtK": relevant_retrieved / max(1, k),
        "reciprocalRank": 1.0 / first_rank if first_rank else 0.0,
        "ndcgAtK": graded_ndcg(selected, grades, k),
        "averagePrecisionAtK": average_precision,
        "noAnswerCorrect": None,
    }


def graded_ndcg(items: list[dict], grades: dict[tuple[str, int], int], k: int) -> float:
    dcg = sum(
        ((2**item["relevance"] - 1) / math.log2(rank + 1))
        for rank, item in enumerate(items[:k], start=1)
        if item["relevance"] > 0
    )
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    ideal = sum(
        ((2**grade - 1) / math.log2(rank + 1))
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / ideal if ideal else 0.0


def summarize(
    results: list[dict],
    top_k: int,
    cutoffs: tuple[int, ...] | None = None,
) -> dict:
    requested_cutoffs = tuple(sorted(set(cutoffs or (top_k,))))
    summaries = {str(k): summarize_at_k(results, k) for k in requested_cutoffs}
    return summaries[str(top_k)] | {"metricsByK": summaries}


def summarize_at_k(results: list[dict], k: int) -> dict:
    answerable = [item for item in results if item["answerable"]]
    unanswerable = [item for item in results if not item["answerable"]]
    case_values = [item["metricsByK"][str(k)] for item in answerable]
    no_answer_values = [item["metricsByK"][str(k)] for item in unanswerable]
    denominator = max(1, len(case_values))
    hits = [item for item in case_values if item["hit"]]
    no_answer_correct = sum(1 for item in no_answer_values if item["noAnswerCorrect"])
    return {
        "totalCases": len(results),
        "answerableCases": len(answerable),
        "unanswerableCases": len(unanswerable),
        "topK": k,
        "recallAtK": sum(item["recallAtK"] for item in case_values) / denominator,
        "precisionAtK": sum(item["precisionAtK"] for item in case_values) / denominator,
        "mrr": sum(item["reciprocalRank"] for item in case_values) / denominator,
        "ndcgAtK": sum(item["ndcgAtK"] for item in case_values) / denominator,
        "mapAtK": sum(item["averagePrecisionAtK"] for item in case_values) / denominator,
        "hitRate": len(hits) / denominator,
        "averageFirstRelevantRank": (
            sum(item["firstRelevantRank"] for item in hits) / max(1, len(hits))
        ),
        "noAnswerAccuracy": no_answer_correct / max(1, len(no_answer_values)),
        "falsePositiveRate": (
            1.0 - no_answer_correct / len(no_answer_values) if no_answer_values else 0.0
        ),
    }


def summarize_confidence_decisions(calibrated: list[dict], raw: list[dict]) -> dict:
    accepted = [
        item for item in calibrated if item.get("retrievalDecision", {}).get("accepted")
    ]
    answerable = [item for item in calibrated if item["answerable"]]
    no_answer = [item for item in calibrated if not item["answerable"]]
    accepted_reliable = sum(1 for item in accepted if item["hit"])
    raw_reliable = sum(1 for item in raw if item["hit"])
    rejected_no_answer = sum(
        1
        for item in no_answer
        if not item.get("retrievalDecision", {}).get("accepted")
    )
    accepted_answerable = sum(
        1
        for item in answerable
        if item.get("retrievalDecision", {}).get("accepted")
    )
    return {
        "cases": len(calibrated),
        "acceptedCases": len(accepted),
        "rejectedCases": len(calibrated) - len(accepted),
        "acceptedPrecision": accepted_reliable / max(1, len(accepted)),
        "reliableCoverage": accepted_reliable / max(1, raw_reliable),
        "answerableAcceptanceRate": accepted_answerable / max(1, len(answerable)),
        "noAnswerCases": len(no_answer),
        "noAnswerAccuracy": rejected_no_answer / max(1, len(no_answer)),
    }


if __name__ == "__main__":
    report = evaluate()
    print("RAG evaluation completed.")
    for key in [
        "totalCases",
        "answerableCases",
        "unanswerableCases",
        "topK",
        "recallAtK",
        "precisionAtK",
        "mrr",
        "ndcgAtK",
        "mapAtK",
        "hitRate",
        "noAnswerAccuracy",
    ]:
        print(f"{key}={report[key]}")
    print(f"qualityGatePassed={report['qualityGate']['passed']}")
    if get_settings().rag_eval_fail_on_regression and not report["qualityGate"]["passed"]:
        raise SystemExit(2)
