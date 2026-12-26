import json
import runpy

from app.eval_suite.blind import candidate_rows, initial_rows, load, score
from app.eval_suite.replay import ROOT, KnowledgeChunk, sandbox
from app.services.knowledge import KnowledgeService, SearchResult, select_facets
from app.services.retrieval_confidence import top_and_margin, requires_exact_local_evidence


def test_no_unreviewed_content_in_default_and_labels_stable():
    with sandbox("custom") as (settings, db, _):
        base = db.query(KnowledgeChunk).order_by(KnowledgeChunk.id).all()
        first = initial_rows(base)
        extended = candidate_rows(first)
        cases, groups, baseline = load(first)
        assert (len(base), len(first), len(extended)) == (31, 41, 57)
        assert {f"{r.source}#{r.source_index}" for r in base} == baseline
        assert len(cases) == 60 and sum(map(len, groups.values())) == 110
        assert load(extended, True)[0] == cases
        assert db.query(KnowledgeChunk).count() == 31
        pilot = json.loads((ROOT.parent / "rag_eval/careharbor-rag-eval.json").read_text(encoding="utf8"))
        prior = pilot["cases"] + json.loads((ROOT / "datasets/corpus_challenge.json").read_text(encoding="utf8"))
        assert {c["question"] for c in cases}.isdisjoint(c["question"] for c in prior)
        assert not settings.knowledge_facet_rerank_enabled
        svc = KnowledgeService(db, settings)
        r = base[0]
        assert svc._expand(SearchResult(r.id, r.source, r.content, .9)).content == r.content
        db.add_all([KnowledgeChunk(source="upload", source_index=i, content=str(i)) for i in range(2)])
        db.flush()
        row = db.query(KnowledgeChunk).filter_by(source="upload", source_index=0).one()
        assert svc._expand(SearchResult(row.id, row.source, row.content, .9)).content == "0\n\n1"


def test_coverage_does_not_discard_missing_groups_or_count_alternatives_twice():
    m = score({"x": [["a","b"], ["c"], []]}, {"x": ["a","b","d","e","c"]}, set("abcde"))
    assert (m["found"], m["missedInRanking"], m["missingInCorpus"]) == (1, 1, 1)
    assert m["complete"] == 0 and m["endToEnd"] == 1/3 and m["recallAvailable"] == .5


def test_facets_preserve_first_and_margin():
    hits = [SearchResult(i, "d", s, v) for i, (s,v) in enumerate([
        ("失眠时的处理", 1.), ("其他", .4), ("导师沟通", .75)])]
    assert top_and_margin(hits) == (1., .25)
    selected = select_facets("我一直失眠睡不好，另外怎么和导师沟通", hits, 2)
    assert selected == [hits[0], hits[2]]


def test_adaptation_and_exact_local_questions():
    assert not requires_exact_local_evidence("刚来学校连食堂和选课都不熟，怎么适应")
    assert requires_exact_local_evidence("我还没适应学校，选课截止时间是哪天")


def test_calibration_cannot_accept_empty_or_hard_rejected_at_zero():
    cal = runpy.run_path(str(ROOT.parents[1] / "scripts/calibrate-rag-confidence.py"))
    rows = [dict(answerable=False, reliable=False, hasCandidates=True,
                 features={"unsupportedExactLocalFact": 1}),
            dict(answerable=False, reliable=False, hasCandidates=False, features={})]
    probs = cal["predict_rows"](rows, {})
    threshold, metrics = cal["choose_threshold"](rows, probs)
    assert threshold > 0 and not metrics["acceptedCases"]


def test_operational_evidence_requires_matching_subject():
    from app.services.retrieval_confidence import has_exact_fact_evidence
    for text in ["校园网初始密码是什么", "Wi-Fi 怎么重置密码", "无线网密码如何修改"]:
        assert not has_exact_fact_evidence(text, "亲密关系中被迫交出密码")
    assert not requires_exact_local_evidence("能用心理预警当评优扣分的依据吗")
    assert requires_exact_local_evidence("心理记录会影响评优吗，评优名单在哪")
