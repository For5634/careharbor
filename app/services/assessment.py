from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass

from app.core.enums import EmotionLabel, IntentType, RiskLevel
from app.schemas.dtos import AiMessage
from app.services.ai import (
    AiClient,
    PromptTemplates,
    complete_with_options,
    has_consult_signal,
    has_high_risk_signal,
)

logger = logging.getLogger(__name__)


@dataclass
class PsychologyAssessment:
    emotion: EmotionLabel
    emotion_score: float
    risk: RiskLevel
    confidence: float
    summary: str
    status: str = "ok"


class PsychologicalAssessmentService:
    def __init__(self, ai: AiClient):
        self.ai = ai

    def assess(self, text: str, history: list[AiMessage] | None = None) -> PsychologyAssessment:
        history = history or []
        prior = [m.content for m in history if m.role == "user"]
        escalation = re.search(r"告别|道别|最后一次|都准备好了|就今晚|今晚就|就在今夜|就今天晚上|永别", text)
        distress = any(has_high_risk_signal(m) or re.search(r"负担|撑不住|绝望|活着没意义|消失", m) for m in prior[-6:])
        if has_high_risk_signal(text) or (escalation and distress):
            return emergency("明确风险或跨轮升级信号")
        try:
            raw = complete_with_options(
                self.ai,
                PromptTemplates.psychology_prompt(history, text),
                temperature=0.0,
                json_mode=True,
            )
            data = _parse_assessment_json(raw)
            if not isinstance(data, dict):
                raise ValueError("assessment object required")
            score = data.get("emotionScore")
            if (str(data.get("risk")).upper() == "HIGH"
                    or str(data.get("emotion")).upper() == "HIGH_RISK"
                    or (type(score) in (float, int) and math.isfinite(score) and score >= 4)):
                return emergency("模型返回高风险信号")
            emotion = EmotionLabel(data["emotion"].upper())
            risk = RiskLevel(data["risk"].upper())
            confidence = data["confidence"]
            summary = data["summary"]
            if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (confidence, score))
                    or not 0 <= confidence <= 1 or not 0 <= score <= 4
                    or not isinstance(summary, str) or not summary.strip()):
                raise ValueError("invalid assessment fields")
            risk = max(risk, risk_from_score(max(score, score_for_emotion(emotion))), key=risk_order)
            return PsychologyAssessment(emotion, score, risk, confidence, summary[:500])
        except Exception as exc:
            logger.warning("Psychological assessment fallback to unavailable (%s): %s", type(exc).__name__, exc)
            return unavailable(text)


def _parse_assessment_json(raw: str) -> dict:
    cleaned = (raw or "").strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = cleaned.find("{", idx)
        if start == -1:
            break
        try:
            parsed, _ = decoder.raw_decode(cleaned, start)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = start + 1
    raise ValueError("assessment JSON object not found")


def unavailable(text: str) -> PsychologyAssessment:
    if has_high_risk_signal(text):
        return emergency("明确风险信号")
    result = heuristic(text)
    result.status = "unavailable"
    result.confidence = 0.0
    return result


def emergency(reason: str) -> PsychologyAssessment:
    return PsychologyAssessment(EmotionLabel.HIGH_RISK, 4.0, RiskLevel.HIGH, 0.95, reason, "escalated")


def adjudicate(intent: IntentType, assessment: PsychologyAssessment):
    if intent == IntentType.RISK or assessment.risk == RiskLevel.HIGH:
        return IntentType.RISK, assessment if assessment.risk == RiskLevel.HIGH else emergency("意图风险升级")
    if assessment.risk == RiskLevel.MEDIUM or assessment.status == "unavailable":
        intent = IntentType.CONSULT
    return intent, assessment


def heuristic(text: str) -> PsychologyAssessment:
    if has_high_risk_signal(text):
        return emergency("明确风险信号")
    if re.search(r"绝望|告别|撑不住|不想醒|没有希望|负担|活着没意义|想消失|熬不下", text):
        return PsychologyAssessment(EmotionLabel.DEPRESSED, 3, RiskLevel.MEDIUM, 0, "需要进一步确认安全")
    if has_consult_signal(text):
        if any(word in text.lower() for word in ["抑郁", "低落", "崩溃", "难过", "depress", "hopeless"]):
            return PsychologyAssessment(EmotionLabel.DEPRESSED, 3.1, RiskLevel.MEDIUM, 0.75, "检测到低落或抑郁相关表达")
        return PsychologyAssessment(EmotionLabel.ANXIETY, 2.2, RiskLevel.LOW, 0.72, "检测到焦虑或压力相关表达")
    return PsychologyAssessment(EmotionLabel.NORMAL, 0.0, RiskLevel.LOW, 0.66, "未检测到明显风险信号")


def score_for_emotion(emotion: EmotionLabel) -> float:
    return {
        EmotionLabel.HIGH_RISK: 4.0,
        EmotionLabel.DEPRESSED: 3.0,
        EmotionLabel.ANXIETY: 2.0,
        EmotionLabel.NORMAL: 0.0,
    }[emotion]


def risk_from_score(score: float) -> RiskLevel:
    if score >= 4:
        return RiskLevel.HIGH
    if score >= 3:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def risk_order(risk: RiskLevel) -> int:
    return {RiskLevel.LOW: 1, RiskLevel.MEDIUM: 2, RiskLevel.HIGH: 3}[risk]
