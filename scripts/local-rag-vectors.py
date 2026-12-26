"""Build local dense replay data from the synthetic benchmark and built-in corpus only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--export-npz", type=Path, help="Optional local embeddings for isolated Chroma tests")
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf8"))
    inputs = {key: data[key] for key in ("documents", "questions")}
    if hashlib.sha256(json.dumps(inputs).encode()).hexdigest() != data["fingerprint"]:
        raise ValueError("manifest content changed")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True, use_safetensors=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)

    @torch.inference_mode()
    def encode(texts):
        result = []
        for i in range(0, len(texts), 8):
            batch = tok(texts[i:i+8], padding=True, truncation=True, max_length=512, return_tensors="pt")
            embeddings = model(**batch.to(device)).last_hidden_state[:, 0].float()
            result.append(torch.nn.functional.normalize(embeddings, dim=-1).cpu())
        return torch.cat(result)

    docs = encode(data["documents"])
    queries = encode(data["questions"])
    result = dict(model=model.config.model_type, checkpoint=args.model.name,
                  modelName=args.model.parent.parent.name if args.model.parent.name == "snapshots" else args.model.name,
                  encoding="CLS, max_length=512, symmetric, exact cosine",
                  fingerprint=data["fingerprint"], scores=(queries @ docs.T).tolist())
    args.output.write_text(json.dumps(result), encoding="utf8")
    if args.export_npz:
        import numpy as np
        np.savez(args.export_npz, documents=docs.cpu().numpy(), queries=queries.cpu().numpy(),
                 fingerprint=data["fingerprint"], checkpoint=args.model.name)
    print(device, queries.shape, docs.shape)


if __name__ == "__main__":
    main()
