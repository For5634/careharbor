from unittest.mock import patch

import pytest

from app.eval_suite.replay import sandbox
from app.services.knowledge import KnowledgeService, SearchResult
from app.services.retrieval_confidence import requires_exact_local_evidence
from app.services.topic_rank import query_topics, topic_score


@pytest.mark.parametrize("text", [
    "我好像要失控了 现在人在教室", "被同学一直针对 现在有点怕去教室",
    "进教室后心跳很快，怎么办", "奖学金落选后很难过", "在食堂被孤立了，非常难受",
])
def test_venue_not_lookup(text):
    assert not requires_exact_local_evidence(text)


@pytest.mark.parametrize("text", [
    "我很焦虑，奖学金申请时间是什么时候？", "下午那节课换教室了吗",
    "我心情不好，告诉我心理中心电话", "考试在哪栋楼", "今天食堂菜单有什么",
])
def test_local_fact_even_with_emotion(text):
    assert requires_exact_local_evidence(text)


def test_topic_evidence_has_no_source_dependency():
    topics = query_topics("作业改了又改，总担心不够完美")
    assert topic_score(topics, "完美主义和拖延") > topic_score(topics, "社交连接与室友冲突")


def test_topic_union_keeps_independent_evidence():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        bm = [SearchResult(i, "a", "普通生活", 100-i) for i in range(16)]
        dense = [SearchResult(20, "b", "完美主义", 0.91)]
        rewrite = [SearchResult(21, "c", "完美主义", 20)]
        original = "我总觉得初稿不够完美"
        hits = svc._fuse_and_rerank(original, dense, bm, 4, rewrite)
        assert {20, 21} <= {r.chunk_id for r in hits}
        assert len({r.chunk_id for r in hits}) == 4
        settings.knowledge_topic_rerank_enabled = False
        assert all(r.chunk_id < 16 for r in svc._fuse_and_rerank(original, dense, bm, 4))


def test_rewrite_cannot_erase_fact_request():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        with patch.object(svc, "_retrieve_vector", return_value=[]) as vector:
            decision = svc.retrieve_with_confidence("学校心理中心电话是多少", rewrite="焦虑")
            assert not decision.accepted
            assert vector.call_args.args[0] == "学校心理中心电话是多少"


def test_explicit_route_disable():
    with sandbox("custom") as (settings, db, _):
        svc = KnowledgeService(db, settings)
        bm = [SearchResult(1, "a", "普通生活", 1)]
        dense = [SearchResult(2, "b", "完美主义", .9)]
        settings.knowledge_hybrid_vector_weight = 0
        assert [r.chunk_id for r in svc._fuse_and_rerank("完美", dense, bm, 4)] == [1]
        before = svc.ranker_fingerprint()
        settings.knowledge_topic_rerank_enabled = False
        assert before != svc.ranker_fingerprint()


def test_dense_replay_validation(tmp_path):
    import json
    from app.eval_suite.dense import manifest, replay
    rows = [SearchResult(1, "a", "知识", 0)]
    cases = [dict(question="原始问题")]
    data = dict(manifest(rows, cases), scores=[[1.2]], modelName="fixture", checkpoint="sample", encoding="cosine")
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid dense"):
        replay(path, rows, cases)
    with pytest.raises(ValueError, match="stale"):
        replay(path, rows, [dict(question="新问题")])
