import json
from types import SimpleNamespace

import pytest

from app.eval_suite.selection import (ROOT, inputs, matrix, sandbox, select, validation_labels)


def test_selection_reserves_two_and_filters_weak_results():
    hits = [SimpleNamespace(chunk_id=i, content=f"doc-{i}") for i in range(8)]
    sims = {i: (.5, .5) for i in range(8)}
    core = set(range(4))
    assert select(hits[:4], hits, sims, core) == hits[:4]
    sims[5] = (.5, .54)  # Weighted gap below 0.03
    assert select(hits[:4], hits, sims, core) == hits[:4]
    sims.update({4: (.6, .6), 6: (.7, .7), 7: (.65, .65)})
    assert select(hits[:4], hits, sims, core) == [hits[0], hits[1], hits[6], hits[7]]
    assert select(hits[:4], [], {}, core) == hits[:4]


def test_manifest_and_holdout():
    with sandbox("custom") as (_, db, _):
        _, rows, batches, _, data = inputs(db, True)
        cases = batches["holdout"]
        groups = validation_labels(rows, cases)
        assert len(groups) == len(cases) == 40
        assert len(data["documents"]) == 171
        assert all("question" in c for c in cases)
        cases[0]["question"] = "changed"
        with pytest.raises(ValueError, match="questions changed"):
            validation_labels(rows, cases)


def test_replay_rejects_wrong_checkpoint_or_invalid_matrix(tmp_path):
    path = tmp_path / "replay.json"
    checkpoint = "7999e1d3359715c523056ef9478215996d62a620"
    data = dict(fingerprint="a", questions=["q"], documents=["d"])
    for ck, fp, scores in [("other", "a", [[0]]), (checkpoint, "b", [[0]]),
                           (checkpoint, "a", [[float("nan")]]), (checkpoint, "a", [[]])]:
        path.write_text(json.dumps(dict(checkpoint=ck, fingerprint=fp, scores=scores)))
        with pytest.raises(ValueError):
            matrix(path, data)


def test_grief_at_venue_is_not_a_local_fact_request():
    from app.services.retrieval_confidence import requires_exact_local_evidence as exact
    assert not exact("在食堂看见家乡菜就掉眼泪，能聊聊吗")
    assert not exact("家人住院，回教室就内疚，怎样向老师开口")
    assert exact("特别内疚没去上课，换教室了吗")
    assert exact("今天很悲伤，食堂几点营业")
