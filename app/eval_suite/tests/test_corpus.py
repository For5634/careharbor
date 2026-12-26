import json
from pathlib import Path
import runpy

from app.chunking import chunk_text

ROOT = Path(__file__).resolve().parents[3]


def test_explicit_boundaries_do_not_bleed():
    marker = "<!-- mb:chunk -->"
    text = f"abcdef\r\n{marker}\r\n\r\n{marker}\nghij"
    assert chunk_text(text, 5, 1) == ["abcde", "ef", "ghij"]
    assert chunk_text(f"abc {marker} xyz", 100, 2) == [f"abc {marker} xyz"]
    for fence in ("~~~", "```"):
        assert len(chunk_text(f"{fence}md\n{marker}\n{fence}", 100, 2)) == 1


def test_curated_passages_are_atomic():
    paths = list((ROOT / "app/knowledge").glob("*.md"))
    total = 0
    for path in paths:
        text = path.read_text(encoding="utf8")
        chunks = chunk_text(text, 512, 64)
        assert len(chunks) == text.count("<!-- mb:chunk -->") + 1, path
        for chunk in chunks:
            assert chunk.startswith("#") and chunk.endswith(("。", ".")), path
            assert "<!-- mb:chunk -->" not in chunk
        total += len(chunks)
    assert total == 31


def test_checked_in_annotations_match_generator():
    generator = runpy.run_path(str(ROOT / "scripts/generate-rag-eval-dataset.py"))
    checked = json.loads(generator["DATASET"].read_text(encoding="utf8"))
    assert generator["build_dataset"]() == checked


def test_challenge_references_and_question_separation():
    from app.eval_suite.challenge import load_cases
    from app.eval_suite.replay import KnowledgeChunk, sandbox

    with sandbox("custom") as (_, db, _):
        rows = db.query(KnowledgeChunk).all()
        cases = load_cases(rows)
        sources = {source for c in cases for source, _ in c["evidence"]}
        assert sources == {r.source for r in rows}
        pilot = json.loads((ROOT / "app/rag_eval/careharbor-rag-eval.json").read_text(encoding="utf8"))
        assert {c["question"] for c in cases}.isdisjoint(c["question"] for c in pilot["cases"])
        assert any(len(c["evidence"]) > 1 for c in cases)
        import pytest
        for row in rows:
            row.content += " changed"
        with pytest.raises(ValueError, match="stale challenge evidence"):
            load_cases(rows)
