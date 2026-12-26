import pytest
from unittest.mock import patch

from app.eval_suite.replay import sandbox
from app.services.knowledge import KnowledgeService, chunk_text
from app.services.retrieval_confidence import requires_exact_local_evidence
from app.services.vector_store import VectorSearchHit


def test_no_redundant_tail():
    assert len(chunk_text("x"*512, 512, 64)) == 1
    assert len(chunk_text("x"*513, 512, 64)) == 2
    with pytest.raises(ValueError):
        chunk_text("x", 10, 10)
    assert not requires_exact_local_evidence("没拿奖学金很焦虑怎么办")


def test_no_stale_hits():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        with patch.object(svc, "vector_store") as store, patch.object(svc, "_ensure_vector_index"):
            store.query.return_value = [VectorSearchHit(i, "old", 0, "obsolete", .9) for i in (1, 99999)]
            assert svc._retrieve_vector("example", 2) == []


def test_empty_and_invalid_upload():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        before = svc.count()
        for file, data in [("x.md", b" "), ("x.pdf", b"invalid"), ("x.exe", b"data"), ("x.md", b"x"*5242881)]:
            with pytest.raises(ValueError):
                svc.ingest_file(file, data)
        assert svc.count() == before
