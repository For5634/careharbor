import pytest

from app.eval_suite.rerank import digest, evaluate, orders, shortlist, WEIGHTS


def test_pool_retains_incumbent_and_spreads_remaining_budget():
    pool = shortlist([1, 2, 3, 4], [[1, 5, 6], [7, 8, 9], [3, 10, 11]], 8)
    assert pool == [1, 2, 3, 4, 7, 5, 8, 10]
    assert len(set(pool)) == len(pool)


def test_cross_preserves_tie_order_and_protects_first_two():
    pool = list(range(16))
    result = orders(pool, [0]*12 + [1]*4)
    assert result["cross"] == [12, 13, 14, 15]
    assert result["protected"] == [0, 1, 12, 13]
    for logits in [[1], [float("nan")]*16, [True]*16]:
        with pytest.raises(ValueError):
            orders(pool, logits)


def test_labels_do_not_change_ranking_and_stale_logits_rejected():
    pool = [str(i) for i in range(16)]
    job = dict(documents={k:"test" for k in pool}, requests=[
        dict(uid="x", query="学习计划", pool=pool, dense=pool)])
    labels = dict(job=digest(job), labels={"x":dict(batch="test", needs=[["15","14"], []], answerable=True)})
    scores = dict(job=digest(job), model=WEIGHTS, scores={"x": list(range(16))})
    r = evaluate(job, labels, scores)
    assert r["summary"]["test"]["routes"]["cross"]["effective"] == 1
    assert r["summary"]["test"]["routes"]["cross"]["complete"] == 0
    labels["labels"]["x"]["needs"] = [["0"]]
    again = evaluate(job, labels, scores)
    assert again["detail"]["test"]["x"]["routes"]["cross"]["top4"] == ["15", "14", "13", "12"]
    scores["job"] = "stale"
    with pytest.raises(ValueError, match="stale"):
        evaluate(job, labels, scores)


def test_no_answer_only_batch_and_empty_need_validation():
    pool = [str(i) for i in range(16)]
    job = dict(documents={k:"test" for k in pool}, requests=[
        dict(uid="x", query="学校心理中心的电话是多少", pool=pool, dense=pool)])
    labels = dict(job=digest(job), labels={"x":dict(batch="test", needs=[], answerable=False)})
    result = evaluate(job, labels)["summary"]["test"]
    assert result["unanswerableCases"] == 1
    assert result["routes"]["selected"]["macroRecall"] is None
    assert result["routes"]["selected"]["unansweredCorrect"] == 1
    labels["labels"]["x"]["answerable"] = True
    with pytest.raises(ValueError, match="invalid needs"):
        evaluate(job, labels)


def test_consensus_requires_independent_rank_and_strict_advantage():
    pool = list(range(16))
    logits = [1, 0, -1, 0, 2] + [0]*11
    assert orders(pool, logits, pool)["consensus"] == pool[:4]
    assert orders(pool, logits, [4, 3, 2, 1])["consensus"] == [0, 1, 4, 3]
    logits[4] = 1
    assert orders(pool, logits, [4, 3, 2, 1])["consensus"] == pool[:4]
