from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.services.vector_store import ChromaKnowledgeStore


def main() -> int:
    settings = get_settings()
    store = ChromaKnowledgeStore(settings)
    if not store.can_embed:
        print(json.dumps({"ok": False, "error": store.error}, ensure_ascii=False, indent=2))
        return 2
    started = time.perf_counter()
    documents = store.embed_documents(["固定起床时间有助于稳定睡眠节律"])
    query = store.embed_query("最近总是睡不着怎么办")
    dimension = len(query)
    valid = (
        dimension > 0
        and len(documents) == 1
        and len(documents[0]) == dimension
        and all(math.isfinite(value) for vector in documents + [query] for value in vector)
    )
    health, detail = store.healthcheck()
    print(
        json.dumps(
            {
                "ok": valid,
                "provider": store.provider,
                "model": store.model,
                "endpoint": store.endpoint,
                "fingerprint": store.fingerprint,
                "queryStrategy": store.query_strategy,
                "dimension": dimension,
                "elapsedSeconds": round(time.perf_counter() - started, 3),
                "health": health,
                "healthDetail": detail,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if valid and health == "UP" else 2


if __name__ == "__main__":
    raise SystemExit(main())
