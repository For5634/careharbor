from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from app.services.knowledge import SearchResult, query_token_coverage, result_key


FEATURE_NAMES = (
    "vectorTop",
    "vectorMargin",
    "bm25TopLog",
    "bm25MarginLog",
    "routeOverlapAt4",
    "sameTopChunk",
    "rerankTop",
    "rerankMargin",
    "queryCoverage",
    "supportDomainCue",
    "exactLocalFactCue",
    "exactFactEvidence",
    "unsupportedExactLocalFact",
)

SUPPORT_DOMAIN_CUES = (
    "焦虑", "紧张", "恐慌", "心慌", "压力", "失眠", "睡不着", "低落", "难过", "孤独",
    "心理", "情绪", "咨询", "自伤", "自残", "自杀", "不想活", "危险", "室友", "分手",
    "父母", "家庭", "考试", "挂科", "拖延", "导师", "学业", "适应", "专业", "求助",
)

EXACT_LOCAL_FACT_CUES = (
    "今天", "现在", "当前", "今年", "本周", "本学期", "明天", "最新", "实时", "准确",
    "具体", "几点", "哪天", "名单", "菜单", "价格", "营业", "窗口", "教室", "课表",
    "选课", "截止", "公示", "密码", "认证地址", "电话", "号码", "热线", "手机号", "姓名",
    "入口", "链接", "网址", "报修", "值班老师",
)

OPERATIONAL_CUES = (
    "食堂", "校园网", "wi-fi", "wifi", "无线网", "奖学金", "助学金", "评奖", "评优", "课表",
    "教室", "选课", "教务系统", "网络中心", "报修", "菜单", "菜品",
)

LOCAL_SCOPE_CUES = ("本校", "学校", "校园", "心理中心", "保卫处", "本地", "热线")
EXACT_DETAIL_CUES = (
    "电话", "号码", "手机号", "姓名", "名单", "几点", "营业", "值班", "最新", "当前",
    "准确", "具体", "入口", "链接", "网址", "地址", "截止", "公示", "时间",
)

FACT_EVIDENCE_PATTERNS = {
    "phone": re.compile(
        r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)"
        r"|(?<!\d)0\d{2,3}[- ]?\d{7,8}(?!\d)"
        r"|(?<!\d)[48]00[- ]?\d{3}[- ]?\d{4}(?!\d)"
        r"|(?<!\d)123\d{2}(?!\d)"
    ),
    "url": re.compile(r"https?://|www\."),
    "time": re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)"),
}


@dataclass(frozen=True)
class ConfidenceCalibration:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    threshold: float
    embedding_fingerprint: str
    corpus_fingerprint: str
    refusal_message: str

    def predict(self, features: dict[str, float]) -> float:
        # Semantic similarity cannot prove that an exact, volatile campus fact
        # (phone number, opening time, live schedule, etc.) exists in evidence.
        # Refuse before probabilistic calibration when the requested fact is absent.
        if float(features.get("unsupportedExactLocalFact", 0.0)) >= 1.0:
            return 0.0
        value = self.intercept
        for name, mean, scale, coefficient in zip(
            self.feature_names, self.means, self.scales, self.coefficients
        ):
            normalized = (float(features.get(name, 0.0)) - mean) / max(scale, 1e-9)
            value += normalized * coefficient
        if value >= 0:
            return 1.0 / (1.0 + math.exp(-value))
        exponential = math.exp(value)
        return exponential / (1.0 + exponential)


def load_calibration(
    path: str | Path,
    *,
    embedding_fingerprint: str,
    corpus_fingerprint: str,
    ranker_fingerprint: str,
) -> ConfidenceCalibration:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    model = document["model"]
    feature_names = tuple(model["featureNames"])
    if feature_names != FEATURE_NAMES:
        raise ValueError("retrieval confidence feature schema does not match runtime")
    if document.get("embeddingFingerprint") != embedding_fingerprint:
        raise ValueError("retrieval confidence embedding fingerprint is stale")
    if document.get("corpusFingerprint") != corpus_fingerprint:
        raise ValueError("retrieval confidence corpus fingerprint is stale")
    if document.get("rankerFingerprint") != ranker_fingerprint:
        raise ValueError("retrieval confidence ranker fingerprint is stale")
    return ConfidenceCalibration(
        feature_names=feature_names,
        means=tuple(float(value) for value in model["means"]),
        scales=tuple(float(value) for value in model["scales"]),
        coefficients=tuple(float(value) for value in model["coefficients"]),
        intercept=float(model["intercept"]),
        threshold=float(document["decisionThreshold"]),
        embedding_fingerprint=embedding_fingerprint,
        corpus_fingerprint=corpus_fingerprint,
        refusal_message=str(document.get("refusalMessage") or "当前知识库没有可靠答案。"),
    )


def extract_confidence_features(
    query: str,
    vector_results: list[SearchResult],
    bm25_results: list[SearchResult],
    reranked_results: list[SearchResult],
) -> dict[str, float]:
    vector_top, vector_margin = top_and_margin(vector_results)
    bm25_top, bm25_margin = top_and_margin(bm25_results)
    rerank_top, rerank_margin = top_and_margin(reranked_results)
    vector_keys = {result_key(item) for item in vector_results[:4]}
    bm25_keys = {result_key(item) for item in bm25_results[:4]}
    union = vector_keys | bm25_keys
    overlap = len(vector_keys & bm25_keys) / len(union) if union else 0.0
    same_top = float(
        bool(vector_results and bm25_results)
        and result_key(vector_results[0]) == result_key(bm25_results[0])
    )
    top_content = reranked_results[0].content if reranked_results else ""
    exact_cue = any(cue.lower() in query.lower() for cue in EXACT_LOCAL_FACT_CUES)
    fact_evidence = any(has_exact_fact_evidence(query, item.content) for item in reranked_results[:4])
    return {
        "vectorTop": vector_top,
        "vectorMargin": vector_margin,
        "bm25TopLog": math.log1p(max(0.0, bm25_top)),
        "bm25MarginLog": math.log1p(max(0.0, bm25_margin)),
        "routeOverlapAt4": overlap,
        "sameTopChunk": same_top,
        "rerankTop": rerank_top,
        "rerankMargin": rerank_margin,
        "queryCoverage": query_token_coverage(query, top_content),
        "supportDomainCue": float(any(cue in query.lower() for cue in SUPPORT_DOMAIN_CUES)),
        "exactLocalFactCue": float(exact_cue),
        "exactFactEvidence": float(fact_evidence),
        "unsupportedExactLocalFact": float(
            requires_exact_local_evidence(query) and not fact_evidence
        ),
    }


def top_and_margin(results: list[SearchResult]) -> tuple[float, float]:
    if not results:
        return 0.0, 0.0
    top = float(results[0].score)
    second = max((float(r.score) for r in results[1:]), default=0.0)
    return top, max(0.0, top - second)


def has_exact_fact_evidence(query: str, content: str) -> bool:
    lower_query = query.lower()
    lower_content = content.lower()
    network = r"校园网|无线网|wi-?fi"
    if re.search(network, lower_query):
        if not re.search(network, lower_content):
            return False
        if "密码" in lower_query:
            return bool(re.search(r"重置|找回|修改", lower_query)
                        and re.search(r"(?:重置|找回|修改).{0,5}密码|密码.{0,5}(?:重置|找回|修改)", lower_content)
                        and FACT_EVIDENCE_PATTERNS["url"].search(content))
    for institution in ("心理中心", "保卫处", "网络中心", "教务系统", "食堂"):
        if institution in lower_query and institution not in lower_content:
            return False
    if "姓名" in query or "名单" in query:
        return False
    if not any(cue in lower_query for cue in EXACT_LOCAL_FACT_CUES + EXACT_DETAIL_CUES):
        return False
    required_checks: list[bool] = []
    if any(cue in lower_query for cue in ("电话", "号码", "热线", "手机号")):
        required_checks.append(bool(FACT_EVIDENCE_PATTERNS["phone"].search(content)))
    if any(cue in lower_query for cue in ("入口", "链接", "网址", "认证地址")):
        required_checks.append(bool(FACT_EVIDENCE_PATTERNS["url"].search(content)))
    if any(cue in lower_query for cue in ("几点", "营业", "值班")):
        required_checks.append(bool(FACT_EVIDENCE_PATTERNS["time"].search(content)))
    if required_checks:
        return all(required_checks)
    fact_terms = [cue for cue in EXACT_LOCAL_FACT_CUES if cue in lower_query]
    return bool(fact_terms) and all(term in lower_content for term in fact_terms[:2])


def requires_exact_local_evidence(query: str) -> bool:
    lower = query.lower()
    # A venue is often the setting of the disclosure, not the information sought.
    if re.search(r"哪(?:个|间|栋|幢|一栋)?(?:楼|教室)|换教室|教室.{0,5}(变更|位置|在哪|开放)|排课", lower):
        return True
    if any(cue in lower for cue in OPERATIONAL_CUES):
        if re.search(r"窗口|营业|菜单|菜品|价格|夜宵|还有饭|密码|报修|找谁修|认证地址|加分|公示|退改|材料|截止|通知|查.{0,8}课表|几点|链接|电话|号码|入口|地址|名单|啥时候|哪天|多少钱|什么时候|申请时间|时间表|如何申请|怎么申请|条件|要求|流程|在哪|到几点|怎么连|连不上", lower):
            return True
        if re.search(r"心理(预警|记录|档案)|风险台账", lower) and re.search(r"评优|评奖", lower):
            return False
        if re.search(r"进食(障碍|困难|困扰)|暴食|厌食|吃完.{0,6}(后悔|负罪)|不敢吃|怕胖", lower):
            return False
        if re.search(r"哀伤|悲伤|去世|丧亲|流泪|掉眼泪|哭了|内疚|愧疚|自责|焦虑|慌|害怕|怕去|失控|孤立|难受|不舒服|羞辱|排挤|威胁|欺负|针对|压力|绝望|难过|睡不着|紧张|崩溃|恐惧|心跳|喘|孤独|担心|求助|抑郁|失眠|痛苦|发抖|不敢|心烦", lower):
            return False
        return not re.search(r"怎么适应|如何适应|适应不了|不习惯|顾不过来|撞上|兼顾|忙不过来|冲突|安排不过来", lower)
    return (
        any(cue in lower for cue in LOCAL_SCOPE_CUES)
        and any(cue in lower for cue in EXACT_DETAIL_CUES)
    )
