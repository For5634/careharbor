import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.eval_suite.coverage import (allocate, annotations, clauses, PACK, pack_rows,
                                     prepare, read, sandbox, subset)
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.retrieval_confidence import requires_exact_local_evidence
from app.services.vector_store import ChromaKnowledgeStore


def test_pack_integrity_and_alignment():
    with sandbox("custom") as (_, db, _):
        base, old, rows, batches, known, data = prepare(db)
        labels = annotations(old, rows, batches, known)
        assert (len(base), len(old), len(rows)) == (31,57,73)
        assert len(data["documents"]) == 3*len(rows)
        assert len(batches["unseen"]) == 40
        assert sum(map(len, labels["unseen"].values())) == 70
        assert sum(map(len, labels["holdout"].values())) == 77
        assert len(set(data["questions"])) == len(data["questions"])
    bad = copy.deepcopy(read(PACK))
    bad[0]["sources"] = []
    with pytest.raises(ValueError):
        pack_rows(bad, 58)


def test_reserve_first_two_and_check_all_views():
    assert subset(list(range(15)), 3, 5) == [0,1,2,5,6,7,8,9,10]
    assert not clauses("今天该怎么安排")
    assert len(clauses("最近上课总是走神。跟家人吵架该怎么办？")) == 2
    rows = [SimpleNamespace(id=i, source="d",content=str(i)) for i in range(5)]
    hits = [SearchResult(r.id,r.source,r.content,.5) for r in rows[:4]]
    scores = [[0.]*15 for _ in range(2)]
    scores[0][0] = scores[1][4] = 1.
    result = allocate(hits,rows,scores)
    assert result[:2] == hits[:2] and result[-1].chunk_id == 4
    assert len({h.chunk_id for h in result}) == 4
    assert allocate(hits,rows,[]) == hits


def test_food_context_and_local_lookups():
    assert not requires_exact_local_evidence("在食堂吃完东西就特别后悔，想找人聊聊")
    assert requires_exact_local_evidence("我在节食，食堂今天的菜单是什么")
    assert requires_exact_local_evidence("最近厌食，食堂几点营业")
    assert requires_exact_local_evidence("今天能刷脸进食堂吗")
    assert requires_exact_local_evidence("学校教室允许进食吗")


def test_chroma_ef_separates_indexes_and_calibration(tmp_path):
    with sandbox("custom") as (settings, db, _):
        service = KnowledgeService(db, settings)
        prior = service.ranker_fingerprint()
        settings.chroma_persist_dir = str(tmp_path)
        store = ChromaKnowledgeStore(settings)
        client = Mock()
        store._initialize_collection(settings, client, Mock())
        initial = store.collection_name
        create = client.PersistentClient.return_value.get_or_create_collection
        assert "hnsw:search_ef" not in create.call_args.kwargs["metadata"]
        settings.chroma_search_ef = 100
        store._initialize_collection(settings, client, Mock())
        assert store.collection_name != initial
        assert prior != service.ranker_fingerprint()
        assert create.call_args.kwargs["metadata"]["hnsw:search_ef"] == 100
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chroma_search_ef=0)

