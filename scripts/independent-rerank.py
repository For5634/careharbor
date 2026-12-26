"""Offline cross-encoder experiment on synthetic questions and candidate passages."""
from pathlib import Path
import hashlib
import json
import math
import os

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "target/independent"
MODEL = WORK / "models/bge-reranker-base"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    h = hashlib.sha256()
    with (MODEL / "model.safetensors").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd":
        raise ValueError("incomplete or invalid model weights")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    manifest = read(WORK / "extended/manifest.json")
    dense = read(WORK / "extended/bge.json")
    labels = read(ROOT / "app/eval_suite/datasets/extended_labels.json")
    questions = read(ROOT / "app/eval_suite/datasets/blind_queries.json")
    keys = read(ROOT / "app/eval_suite/datasets/blind_labels.json")["hashes"]
    keys.update(labels["hashes"])
    docs = manifest["documents"]
    if [q["question"] for q in questions] != manifest["questions"] or [
            hashlib.sha256(c.encode()).hexdigest() for c in docs] != list(keys.values()):
        raise ValueError("questions or corpus changed")
    if dense["fingerprint"] != manifest["fingerprint"] or len(dense["scores"]) != len(questions):
        raise ValueError("stale scores")
    if any(len(row) != len(docs) or any(type(x) not in (float, int) or not math.isfinite(x)
                                          or abs(x) > 1.00001 for x in row) for row in dense["scores"]):
        raise ValueError("invalid dense matrix")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True)
    if device == "cuda":
        model.half()
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    details = {}
    with torch.inference_mode():
        for q, row in zip(questions, dense["scores"]):
            ids = sorted(range(len(docs)), key=lambda i: -row[i])[:16]
            scores = {}
            for offset in range(0, len(ids), 2):
                batch = ids[offset:offset+2]
                inputs = tokenizer([q["question"]]*len(batch), [docs[i] for i in batch],
                                   max_length=512, padding=True, truncation=True, return_tensors="pt")
                logits = model(**inputs.to(device)).logits.flatten().float()
                if not torch.isfinite(logits).all():
                    raise ValueError("invalid logits")
                scores.update(zip(batch, logits.tolist()))
            ranked = [list(keys)[i] for i in sorted(ids, key=lambda i: -scores[i])[:4]]
            needs = labels["groups"][q["id"]]
            details[q["id"]] = dict(top4=ranked, hits=sum(bool(set(g).intersection(ranked)) for g in needs),
                                    total=len(needs))
    result = dict(route="BGE-small top16 + BGE-reranker-base", cases=len(details),
                  hits=sum(x["hits"] for x in details.values()), needs=sum(x["total"] for x in details.values()),
                  complete=sum(x["hits"] == x["total"] for x in details.values()), details=details)
    (WORK / "cross-encoder.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("COMPLETE", result["hits"], result["needs"])


if __name__ == "__main__":
    main()
