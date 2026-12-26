"""Run frozen synthetic shortlists locally. The scorer never reads judgments."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "target/independent/models/bge-reranker-base"
WORK = ROOT / "target/next"


def main():
    h = hashlib.sha256()
    with (MODEL / "model.safetensors").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd":
        raise ValueError("invalid model checksum")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    job = json.loads((WORK / "job.json").read_text(encoding="utf8"))
    digest = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True, use_safetensors=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model.half()
    model.eval().to(device)
    scores = {}
    pairs = [(row["uid"], i, row["query"], job["documents"][k])
             for row in job["requests"] for i, k in enumerate(row["pool"])]
    for row in job["requests"]:
        scores[row["uid"]] = [None] * len(row["pool"])
    pairs.sort(key=lambda x: len(x[2])+len(x[3]))
    start = perf_counter()
    print(device, len(pairs), "pairs", flush=True)
    with torch.inference_mode():
        for start_idx in range(0, len(pairs), 8):
            batch = pairs[start_idx:start_idx+8]
            inputs = tokenizer([p[2] for p in batch], [p[3] for p in batch], max_length=512,
                               padding=True, truncation=True, return_tensors="pt")
            logits = model(**inputs.to(device)).logits.flatten().float()
            if len(logits) != len(batch) or not torch.isfinite(logits).all():
                raise ValueError("invalid logits")
            for (uid, i, _, _), value in zip(batch, logits.tolist()):
                scores[uid][i] = value
            if start_idx % 400 == 0:
                print(start_idx+len(batch), flush=True)
    report = dict(job=digest, model=h.hexdigest(), scores=scores, device=device,
                  seconds=perf_counter()-start, pairs=len(pairs))
    (WORK / "scores.json").write_text(json.dumps(report), encoding="utf8")
    print("COMPLETE", len(scores), report["seconds"])


if __name__ == "__main__":
    main()
