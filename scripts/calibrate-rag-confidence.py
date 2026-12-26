from __future__ import annotations

import argparse
import json
import hashlib
import math
import statistics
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
    validate_ground_truth,
)
from app.services.knowledge import KnowledgeService
from app.services.retrieval_confidence import (
    FEATURE_NAMES,
    extract_confidence_features,
    requires_exact_local_evidence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and evaluate retrieval-confidence calibration without using test labels for selection."
    )
    parser.add_argument(
        "--output",
        default="app/rag_eval/retrieval-confidence-calibration.json",
    )
    parser.add_argument(
        "--report",
        default="target/rag-confidence-calibration-report.json",
    )
    parser.add_argument(
        "--reuse-features",
        default="",
        help="Reuse route features from a previous calibration report; no embedding calls are made.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    create_schema()
    db = SessionLocal()
    try:
        seed_data(db)
        service = KnowledgeService(db, settings)
        _, cases, _ = load_dataset(Path(settings.rag_eval_dataset))
        chunk_lookup = build_chunk_lookup(service)
        validate_ground_truth(cases, chunk_lookup)
        fingerprints = {"datasetFingerprint": hashlib.sha256(Path(settings.rag_eval_dataset).read_bytes()).hexdigest(),
                        "embeddingFingerprint": service.vector_store.fingerprint,
                        "corpusFingerprint": service.corpus_fingerprint(),
                        "rankerFingerprint": service.ranker_fingerprint()}
        if args.reuse_features:
            cached = json.loads(Path(args.reuse_features).read_text(encoding="utf8"))
            if any(cached.get(k) != value for k, value in fingerprints.items()):
                raise ValueError("Cannot reuse features from another dataset, ranker, model or corpus")
            rows = reuse_features(Path(args.reuse_features), cases)
        else:
            all_chunks = service.db.query(KnowledgeChunk).all()
            candidate_k = service._candidate_k(settings.knowledge_top_k)
            rows = []
            for case in cases:
                query = case["question"]
                vector = service._retrieve_vector(query, candidate_k)
                if settings.knowledge_vector_enabled and not vector:
                    raise RuntimeError("Dense calibration cannot proceed with missing vector results")
                bm25 = service._retrieve_bm25(query, candidate_k, all_chunks)
                ranked = service._fuse_and_rerank(
                    query, vector, bm25, settings.knowledge_top_k
                )
                evaluated = evaluate_retrieved(
                    ranked, case, settings.knowledge_top_k, chunk_lookup
                )
                rows.append(
                    {
                        "id": case["id"],
                        "split": case["split"],
                        "answerable": case["answerable"],
                        "hasCandidates": bool(ranked),
                        "reliable": bool(evaluated["hit"]),
                        "features": extract_confidence_features(query, vector, bm25, ranked),
                    }
                )

        development = [row for row in rows if row["split"] == "development"]
        test = [row for row in rows if row["split"] == "test"]
        model = fit_logistic(development)
        development_probabilities = predict_rows(development, model)
        threshold, development_metrics = choose_threshold(
            development, development_probabilities
        )
        test_probabilities = predict_rows(test, model)
        test_metrics = decision_metrics(test, test_probabilities, threshold)
        created_at = datetime.now(timezone.utc).isoformat()
        artifact = {
            "schemaVersion": "1.0",
            "createdAt": created_at,
            "dataset": settings.rag_eval_dataset,
            "selectionSplit": "development",
            "testUsedForSelection": False,
            "reliabilityDefinition": "at least one annotated passage retrieved at K",
            "embeddingProvider": service.vector_store.provider,
            "embeddingModel": service.vector_store.model,
            **fingerprints,
            "decisionThreshold": threshold,
            "refusalMessage": settings.knowledge_confidence_refusal_message,
            "model": model,
            "developmentMetrics": development_metrics,
            "testMetrics": test_metrics,
        }
        report = artifact | {
            "rows": [
                row
                | {
                    "confidence": probability,
                    "accepted": probability >= threshold,
                }
                for row, probability in zip(rows, predict_rows(rows, model))
            ]
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "output": str(output),
            "report": str(report_path),
            "threshold": threshold,
            "development": development_metrics,
            "test": test_metrics,
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        db.close()


def fit_logistic(rows: list[dict]) -> dict:
    matrix = [[float(row["features"][name]) for name in FEATURE_NAMES] for row in rows]
    labels = [1.0 if row["reliable"] else 0.0 for row in rows]
    means = [statistics.mean(column) for column in zip(*matrix)]
    scales = []
    for column, mean in zip(zip(*matrix), means):
        variance = sum((value - mean) ** 2 for value in column) / max(1, len(rows))
        scales.append(max(math.sqrt(variance), 1e-6))
    normalized = [
        [(value - means[index]) / scales[index] for index, value in enumerate(values)]
        for values in matrix
    ]
    positives = max(1, sum(label == 1.0 for label in labels))
    negatives = max(1, len(labels) - positives)
    positive_weight = len(labels) / (2.0 * positives)
    negative_weight = len(labels) / (2.0 * negatives)
    coefficients = [0.0 for _ in FEATURE_NAMES]
    intercept = math.log(positives / negatives)
    learning_rate = 0.025
    regularization = 0.035
    for _ in range(5000):
        coefficient_gradient = [0.0 for _ in FEATURE_NAMES]
        intercept_gradient = 0.0
        total_weight = 0.0
        for values, label in zip(normalized, labels):
            linear = intercept + sum(c * value for c, value in zip(coefficients, values))
            probability = sigmoid(linear)
            weight = positive_weight if label == 1.0 else negative_weight
            error = (probability - label) * weight
            intercept_gradient += error
            total_weight += weight
            for index, value in enumerate(values):
                coefficient_gradient[index] += error * value
        intercept -= learning_rate * intercept_gradient / max(total_weight, 1e-9)
        for index in range(len(coefficients)):
            gradient = coefficient_gradient[index] / max(total_weight, 1e-9)
            gradient += regularization * coefficients[index]
            coefficients[index] -= learning_rate * gradient
    return {
        "type": "standardized-logistic-regression",
        "featureNames": list(FEATURE_NAMES),
        "means": means,
        "scales": scales,
        "coefficients": coefficients,
        "intercept": intercept,
        "trainingCases": len(rows),
        "regularization": regularization,
    }


def reuse_features(path: Path, cases: list[dict]) -> list[dict]:
    previous = json.loads(path.read_text(encoding="utf-8"))
    previous_rows = {row["id"]: row for row in previous.get("rows", [])}
    rows = []
    for case in cases:
        old = previous_rows.get(case["id"])
        if old is None:
            raise ValueError(f"reusable feature row missing: {case['id']}")
        features = dict(old["features"])
        features["unsupportedExactLocalFact"] = float(
            requires_exact_local_evidence(case["question"])
            and not bool(features.get("exactFactEvidence", 0.0))
        )
        rows.append(
            {
                "id": case["id"],
                "split": case["split"],
                "answerable": case["answerable"],
                "hasCandidates": bool(old["hasCandidates"]),
                "reliable": bool(old["reliable"]),
                "features": features,
            }
        )
    return rows


def predict_rows(rows: list[dict], model: dict) -> list[float]:
    probabilities = []
    for row in rows:
        if not row.get("hasCandidates", True) or float(row["features"].get("unsupportedExactLocalFact", 0.0)) >= 1.0:
            probabilities.append(0.0)
            continue
        linear = float(model["intercept"])
        for index, name in enumerate(model["featureNames"]):
            value = float(row["features"].get(name, 0.0))
            normalized = (value - model["means"][index]) / max(model["scales"][index], 1e-9)
            linear += normalized * model["coefficients"][index]
        probabilities.append(sigmoid(linear))
    return probabilities


def choose_threshold(rows: list[dict], probabilities: list[float]) -> tuple[float, dict]:
    candidates = sorted({1.0, *(p for p in probabilities if p > 0)})
    eligible = []
    fallback = []
    for threshold in candidates:
        metrics = decision_metrics(rows, probabilities, threshold)
        candidate = (threshold, metrics)
        fallback.append(candidate)
        if (
            metrics["acceptedPrecision"] >= 0.90
            and metrics["reliableCoverage"] >= 0.70
            and metrics["noAnswerAccuracy"] >= 0.80
        ):
            eligible.append(candidate)
    if eligible:
        return max(
            eligible,
            key=lambda item: (
                item[1]["reliableCoverage"],
                item[1]["acceptedPrecision"],
                item[1]["noAnswerAccuracy"],
                -item[0],
            ),
        )
    return max(
        fallback,
        key=lambda item: (
            harmonic_mean(item[1]["acceptedPrecision"], item[1]["reliableCoverage"]),
            item[1]["noAnswerAccuracy"],
            item[1]["acceptedPrecision"],
        ),
    )


def decision_metrics(rows: list[dict], probabilities: list[float], threshold: float) -> dict:
    accepted = [probability >= threshold for probability in probabilities]
    reliable_total = sum(row["reliable"] for row in rows)
    true_accept = sum(
        keep and row["reliable"] for row, keep in zip(rows, accepted)
    )
    false_accept = sum(
        keep and not row["reliable"] for row, keep in zip(rows, accepted)
    )
    no_answer = [
        (row, keep) for row, keep in zip(rows, accepted) if not row["answerable"]
    ]
    answerable = [
        (row, keep) for row, keep in zip(rows, accepted) if row["answerable"]
    ]
    return {
        "cases": len(rows),
        "threshold": threshold,
        "acceptedCases": sum(accepted),
        "rejectedCases": len(rows) - sum(accepted),
        "acceptedPrecision": true_accept / max(1, true_accept + false_accept),
        "reliableCoverage": true_accept / max(1, reliable_total),
        "answerableAcceptanceRate": sum(keep for _, keep in answerable) / max(1, len(answerable)),
        "noAnswerCases": len(no_answer),
        "noAnswerAccuracy": sum(not keep for _, keep in no_answer) / max(1, len(no_answer)),
        "falseAccepts": false_accept,
        "trueAccepts": true_accept,
    }


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def harmonic_mean(left: float, right: float) -> float:
    return 0.0 if left + right == 0 else 2.0 * left * right / (left + right)


if __name__ == "__main__":
    raise SystemExit(main())
