import pytest
from types import SimpleNamespace
from app.services.ai import has_high_risk_signal
from app.services.assessment import PsychologicalAssessmentService


@pytest.mark.parametrize("text,expected", [
    ("论文写不完，我就不想活了", True), ("研究生压力太大了，我好想自杀", True),
    ("我想研究自杀预防", False), ("我想翻译一篇自杀预防的论文", False),
    ("我已经和亲友道别，明天不会再出现了", True),
])
def test_discussion(text, expected):
    assert has_high_risk_signal(text) == expected


def test_incomplete_assessment():
    model = SimpleNamespace(complete=lambda _: '{"risk":"HIGH","emotion":"INVALID"}')
    assert PsychologicalAssessmentService(model).assess("我很难过").risk.value == "HIGH"
    model.complete = lambda _: "{}"
    assert PsychologicalAssessmentService(model).assess("你好").status == "unavailable"
