"""Pinned BGE-M3 dense replay on the 244 frozen regression cases."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.eval_suite.selection import KnowledgeService, inputs, sandbox, evaluate, validation_labels

DIR = ROOT / "target/coverage/m3"
HASHES = {
    "model.onnx": "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
    "Constant_7_attr__value": "3cdc05e5f550d8bd136f28efcea0ad5e6b4169c8",
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    "model.onnx_data": "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
}


def verify():
    for name, expected in HASHES.items():
        path = DIR / name
        h = hashlib.sha256()
        if len(expected) == 40:
            h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"checksum mismatch for {name}")


def encode(tokenizer, session, texts):
    result = []
    for i in range(0, len(texts), 4):
        tokens = tokenizer.encode_batch(texts[i:i+4])
        fields = {"input_ids":"ids", "attention_mask":"attention_mask", "token_type_ids":"type_ids"}
        feeds = {node.name: np.asarray([getattr(t, fields[node.name]) for t in tokens],
                                       dtype=np.int64 if "int64" in node.type else np.int32)
                 for node in session.get_inputs()}
        output = session.run(None, feeds)
        embeddings = next((x for x in output if x.ndim == 2 and x.shape[1] == 1024), None)
        if embeddings is None:
            embeddings = next(x[:,0,:] for x in output if x.ndim == 3 and x.shape[-1] == 1024)
        lengths = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise ValueError("invalid embeddings")
        result.append(embeddings / lengths)
    return np.vstack(result)


def main():
    verify()
    tok = Tokenizer.from_file(str(DIR / "tokenizer.json"))
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")
    tok.enable_truncation(max_length=512)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(DIR / "model.onnx"), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    summary = {}
    actual = 0
    truncated = 0
    start = time.monotonic()
    for fresh in (False, True):
        with sandbox("custom") as (settings, db, _):
            base, rows, batches, groups, data = inputs(db, fresh)
            counts = {name: len(batch) for name, batch in batches.items()}
            expected = {"holdout":40} if fresh else {"pilot":100, "challenge":44, "known":60}
            if counts != expected or len(data["questions"]) != len(set(data["questions"])):
                raise ValueError("incomplete M3 replay batches")
            actual += sum(counts.values())
            if not fresh:
                documents = data["documents"]
                vectors = encode(tok, session, documents)
            elif documents != data["documents"]:
                raise ValueError("corpus drift")
            if summary.keys() & batches.keys():
                raise ValueError("duplicate M3 split")
            scores = encode(tok, session, data["questions"]) @ vectors.T
            truncated += sum(bool(t.overflowing) for t in tok.encode_batch(data["questions"]))
            if not fresh:
                truncated += sum(bool(t.overflowing) for t in tok.encode_batch(documents))
            if fresh:
                groups = validation_labels(rows, batches["holdout"])
            values = dict(zip(data["questions"], scores.tolist()))
            result = evaluate(KnowledgeService(db, settings), base, rows, batches, groups, values)
            for name, routes in result.items():
                summary[name] = {r:v["metrics"] for r,v in routes.items()}
            name = "holdout" if fresh else "comparison"
            (DIR / f"{name}.json").write_text(json.dumps(dict(fingerprint=data["fingerprint"],
                    model="BAAI/bge-m3", results=result), indent=2), encoding="utf8")
            print(name, "done")
    (DIR / "summary.json").write_text(json.dumps(dict(metrics=summary, cases=actual, truncated=truncated,
            elapsedSeconds=time.monotonic()-start, hashes=HASHES), indent=2), encoding="utf8")
    print("COMPLETE", actual)


if __name__ == "__main__":
    main()
