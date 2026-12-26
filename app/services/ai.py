from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import threading
import time
from typing import Any, Iterable
import weakref

import httpx

from app.core.config import Settings
from app.core.enums import IntentType, RiskLevel
from app.schemas.dtos import AiMessage

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_ORIGINAL_HTTPX_POST = httpx.post
_ORIGINAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient
_HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0)
_HTTP_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=16)
_SYNC_CLIENT_LOCK = threading.Lock()
_SYNC_HTTP_CLIENTS: dict[bool, httpx.Client] = {}
_ASYNC_HTTP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[bool, httpx.AsyncClient]] = weakref.WeakKeyDictionary()


def get_sync_http_client(*, trust_env: bool = True) -> httpx.Client:
    """Return a shared pooled httpx.Client for keep-alive reuse across sync LLM calls."""
    key = bool(trust_env)
    client = _SYNC_HTTP_CLIENTS.get(key)
    if client is None or client.is_closed:
        with _SYNC_CLIENT_LOCK:
            client = _SYNC_HTTP_CLIENTS.get(key)
            if client is None or client.is_closed:
                client = httpx.Client(
                    timeout=_HTTP_TIMEOUT,
                    limits=_HTTP_LIMITS,
                    trust_env=key,
                )
                _SYNC_HTTP_CLIENTS[key] = client
    return client


def close_sync_http_client() -> None:
    """Close all shared sync HTTP clients cleanly on app shutdown."""
    with _SYNC_CLIENT_LOCK:
        clients = list(_SYNC_HTTP_CLIENTS.values())
        _SYNC_HTTP_CLIENTS.clear()
    for client in clients:
        if not client.is_closed:
            client.close()


def get_async_http_client(*, trust_env: bool = True) -> httpx.AsyncClient:
    """Return an event-loop-scoped pooled httpx.AsyncClient for streaming LLM calls."""
    loop = asyncio.get_running_loop()
    key = bool(trust_env)
    bucket = _ASYNC_HTTP_CLIENTS.get(loop)
    if bucket is None:
        bucket = {}
        _ASYNC_HTTP_CLIENTS[loop] = bucket
    client = bucket.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT,
            limits=_HTTP_LIMITS,
            trust_env=key,
        )
        bucket[key] = client
    return client


async def close_async_http_clients() -> None:
    """Close pooled async HTTP clients attached to the current event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    bucket = _ASYNC_HTTP_CLIENTS.pop(loop, None)
    if not bucket:
        return
    for client in bucket.values():
        if not client.is_closed:
            await client.aclose()


@asynccontextmanager
async def _acquire_async_http_client(*, trust_env: bool):
    # Honor monkeypatched httpx.AsyncClient in unit tests while pooling in production.
    if httpx.AsyncClient is not _ORIGINAL_HTTPX_ASYNC_CLIENT:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT, trust_env=trust_env) as client:
            yield client
        return
    yield get_async_http_client(trust_env=trust_env)


class PromptTemplates:
    @staticmethod
    def intent_prompt(history: list[AiMessage], user_input: str) -> list[AiMessage]:
        return [
            AiMessage(role="system", content=(
                "你是一个用户意图分类器，只做意图识别，不回答问题。"
                "只输出 CHAT、CONSULT、RISK 之一。CHAT 包含普通闲聊、学习、编程、作业、校园事务；"
                "CONSULT 包含压力、焦虑、低落、失眠、情绪倾诉；RISK 包含自杀、自残、伤人或即时危险信号。"
            )),
            AiMessage(role="user", content=f"最近上下文：\n{format_history(history)}\n\n当前输入：\n{user_input}"),
        ]

    @staticmethod
    def psychology_prompt(history: list[AiMessage], user_input: str) -> list[AiMessage]:
        return [
            AiMessage(role="system", content=(
                "你负责分析校园心理健康消息。只返回严格 JSON："
                '{"emotion":"NORMAL|ANXIETY|DEPRESSED|HIGH_RISK","emotionScore":0.0,'
                '"risk":"LOW|MEDIUM|HIGH","confidence":0.0,"summary":"short reason"}'
            )),
            AiMessage(role="user", content=f"最近上下文：\n{format_history(history)}\n\n当前输入：\n{user_input}"),
        ]

    @staticmethod
    def answer_system_prompt(intent: IntentType, risk: RiskLevel, context: str, display_name: str, skill_context: str = "") -> AiMessage:
        if intent == IntentType.CHAT:
            content = (
                "你是 CareHarbor，一个面向学生的日常陪伴与校园生活助手。"
                "普通学习、编程、校园事务和通用问题请自然、准确、直接地回答。"
                "不要主动做心理测评，不要输出风险等级、心理标签、诊断结论或报告口吻。"
                f"学生显示名：{display_name}"
            )
            return AiMessage(role="system", content=content)
        crisis_rule = ""
        if risk == RiskLevel.HIGH:
            crisis_rule = (
                "\n高风险处理规则：先回应情绪，再关注当前安全；鼓励用户立刻联系身边可信任的人、"
                "学校辅导员/心理中心或当地紧急救助；不提供任何危险操作细节。"
            )
        content = (
            "你是 CareHarbor，一个面向学生的校园心理关怀智能体。"
            "回答要共情、谨慎、非评判，不诊断疾病，不开药，不替代持证心理咨询师。"
            "不要向学生输出风险等级、报告分数或后台标签。"
            "优先基于检索知识回答；知识不足时明确说明并给出安全通用建议。"
            f"\n学生显示名：{display_name}\n检索知识：\n{context}\n\n可用 skill 指引：\n{skill_context or '无'}{crisis_rule}"
        )
        return AiMessage(role="system", content=content)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 1) // 2)


def _build_usage(
    messages: list[AiMessage],
    output_text: str,
    raw_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt_text = "\n".join(m.content or "" for m in messages)
    prompt_chars = len(prompt_text)
    completion_chars = len(output_text or "")
    if isinstance(raw_usage, dict) and raw_usage:
        prompt_tokens = raw_usage.get("prompt_tokens")
        completion_tokens = raw_usage.get("completion_tokens")
        total_tokens = raw_usage.get("total_tokens")
        if prompt_tokens is None and "prompt_eval_count" in raw_usage:
            prompt_tokens = raw_usage.get("prompt_eval_count")
        if completion_tokens is None and "eval_count" in raw_usage:
            completion_tokens = raw_usage.get("eval_count")
        if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
            p_tok = int(prompt_tokens or 0)
            c_tok = int(completion_tokens or 0)
            t_tok = int(total_tokens) if total_tokens is not None else p_tok + c_tok
            return {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "prompt_chars": prompt_chars,
                "completion_chars": completion_chars,
                "estimated": False,
            }
    est_prompt = _estimate_tokens(prompt_text)
    est_completion = _estimate_tokens(output_text or "")
    return {
        "prompt_tokens": est_prompt,
        "completion_tokens": est_completion,
        "total_tokens": est_prompt + est_completion,
        "prompt_chars": prompt_chars,
        "completion_chars": completion_chars,
        "estimated": True,
    }


class AiClient:
    def __init__(self, settings: Settings, retry_backoff_seconds: float | None = None):
        self.settings = settings
        self.retry_backoff_seconds = retry_backoff_seconds
        self.last_telemetry: dict[str, Any] | None = None

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        return (base_url or "").strip().rstrip("/")

    def _retry_config(self) -> tuple[int, float]:
        max_retries = max(0, int(getattr(self.settings, "ai_max_retries", 2)))
        backoff = (
            self.retry_backoff_seconds
            if self.retry_backoff_seconds is not None
            else float(getattr(self.settings, "ai_retry_backoff_seconds", 0.5))
        )
        return max_retries, max(0.0, backoff)

    @staticmethod
    def _sync_post(
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str] | None = None,
        timeout: float | httpx.Timeout = 60.0,
        trust_env: bool = True,
    ):
        # Honor monkeypatched httpx.post in unit tests while pooling connections in production.
        if httpx.post is not _ORIGINAL_HTTPX_POST:
            return httpx.post(url, headers=headers, json=json, timeout=timeout)
        return get_sync_http_client(trust_env=trust_env).post(url, headers=headers, json=json, timeout=timeout)

    def _record_telemetry(
        self,
        provider: str,
        model: str,
        mode: str,
        started_at: float,
        messages: list[AiMessage],
        output_text: str,
        raw_usage: dict[str, Any] | None = None,
        attempts: int = 1,
    ) -> dict[str, Any]:
        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        usage = _build_usage(messages, output_text, raw_usage)
        telemetry = {
            "provider": provider,
            "model": model,
            "mode": mode,
            "latency_ms": latency_ms,
            "attempts": attempts,
            "usage": usage,
        }
        self.last_telemetry = telemetry
        logger.debug(
            "AI call provider=%s model=%s mode=%s latency_ms=%.2f attempts=%d total_tokens=%d estimated=%s",
            provider,
            model,
            mode,
            latency_ms,
            attempts,
            usage["total_tokens"],
            usage["estimated"],
        )
        return telemetry

    def complete(self, messages: list[AiMessage]) -> str:
        provider = self.settings.ai_provider.lower()
        if provider == "ollama":
            return self._ollama(messages, stream=False)
        if provider == "openai":
            return self._openai(messages, stream=False)
        started_at = time.perf_counter()
        text = self._mock(messages)
        self._record_telemetry("mock", "mock", "complete", started_at, messages, text)
        return text

    async def stream(self, messages: list[AiMessage]):
        provider = self.settings.ai_provider.lower()
        if provider == "ollama":
            async for token in self._ollama_stream(messages):
                yield token
            return
        if provider == "openai":
            async for token in self._openai_stream(messages):
                yield token
            return
        started_at = time.perf_counter()
        text = self._mock(messages)
        for chunk in split_text(text, 12):
            yield chunk
        self._record_telemetry("mock", "mock", "stream", started_at, messages, text)

    def _ollama(self, messages: list[AiMessage], stream: bool) -> str:
        started_at = time.perf_counter()
        base_url = self._normalize_base_url(self.settings.ollama_base_url)
        url = f"{base_url}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "messages": [m.model_dump() for m in messages],
            "stream": stream,
            "options": {"temperature": self.settings.ai_temperature, "num_predict": self.settings.ai_max_tokens},
        }
        max_retries, backoff = self._retry_config()
        for attempt in range(max_retries + 1):
            try:
                response = self._sync_post(url, json=payload, timeout=60.0, trust_env=False)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= max_retries:
                    raise
                delay = backoff * (2 ** attempt)
                logger.warning("Ollama request error (%s), retry %d/%d in %.2fs", type(exc).__name__, attempt + 1, max_retries, delay)
                if delay > 0:
                    time.sleep(delay)
                continue
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = backoff * (2 ** attempt)
                logger.warning("Ollama returned HTTP %d, retry %d/%d in %.2fs", response.status_code, attempt + 1, max_retries, delay)
                if delay > 0:
                    time.sleep(delay)
                continue
            response.raise_for_status()
            body = response.json()
            if body.get("error"):
                raise RuntimeError(f"Ollama error: {body['error']}")
            content = (body.get("message") or {}).get("content", "")
            raw_usage = {
                key: body[key]
                for key in ("prompt_eval_count", "eval_count")
                if key in body
            } or None
            self._record_telemetry(
                "ollama",
                self.settings.ollama_model,
                "complete",
                started_at,
                messages,
                content,
                raw_usage=raw_usage,
                attempts=attempt + 1,
            )
            return content
        raise RuntimeError("Ollama request failed after retries")  # pragma: no cover

    async def _ollama_stream(self, messages: list[AiMessage]):
        started_at = time.perf_counter()
        base_url = self._normalize_base_url(self.settings.ollama_base_url)
        url = f"{base_url}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "messages": [m.model_dump() for m in messages],
            "stream": True,
            "options": {"temperature": self.settings.ai_temperature, "num_predict": self.settings.ai_max_tokens},
        }
        max_retries, backoff = self._retry_config()
        chunks: list[str] = []
        raw_usage: dict[str, Any] | None = None
        attempts_used = 1
        try:
            async with _acquire_async_http_client(trust_env=False) as client:
                for attempt in range(max_retries + 1):
                    attempts_used = attempt + 1
                    retry_delay: float | None = None
                    try:
                        async with client.stream("POST", url, json=payload) as response:
                            status_code = getattr(response, "status_code", 200)
                            if status_code in RETRYABLE_STATUS_CODES and attempt < max_retries and not chunks:
                                retry_delay = backoff * (2 ** attempt)
                                logger.warning(
                                    "Ollama stream returned HTTP %d before first token, retry %d/%d in %.2fs",
                                    status_code,
                                    attempt + 1,
                                    max_retries,
                                    retry_delay,
                                )
                            else:
                                response.raise_for_status()
                                async for line in response.aiter_lines():
                                    if not line:
                                        continue
                                    data = json.loads(line)
                                    if data.get("error"):
                                        raise RuntimeError(f"Ollama stream error: {data['error']}")
                                    if "prompt_eval_count" in data or "eval_count" in data:
                                        raw_usage = {
                                            key: data[key]
                                            for key in ("prompt_eval_count", "eval_count")
                                            if key in data
                                        }
                                    token = (data.get("message") or {}).get("content", "")
                                    if token:
                                        chunks.append(token)
                                        yield token
                                break
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        if chunks or attempt >= max_retries:
                            raise
                        retry_delay = backoff * (2 ** attempt)
                        logger.warning(
                            "Ollama stream connect error (%s) before first token, retry %d/%d in %.2fs",
                            type(exc).__name__,
                            attempt + 1,
                            max_retries,
                            retry_delay,
                        )
                    if retry_delay is not None:
                        if retry_delay > 0:
                            await asyncio.sleep(retry_delay)
                        continue
        finally:
            self._record_telemetry(
                "ollama",
                self.settings.ollama_model,
                "stream",
                started_at,
                messages,
                "".join(chunks),
                raw_usage=raw_usage,
                attempts=attempts_used,
            )

    def _openai(self, messages: list[AiMessage], stream: bool) -> str:
        started_at = time.perf_counter()
        base_url = self._normalize_base_url(self.settings.openai_base_url)
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = {
            "model": self.settings.openai_model,
            "messages": [m.model_dump() for m in messages],
            "temperature": self.settings.ai_temperature,
            "max_tokens": self.settings.ai_max_tokens,
            "stream": stream,
        }
        max_retries, backoff = self._retry_config()

        for attempt in range(max_retries + 1):
            try:
                response = self._sync_post(url, headers=headers, json=payload, timeout=60.0, trust_env=True)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= max_retries:
                    raise
                delay = backoff * (2 ** attempt)
                logger.warning(
                    "OpenAI request error (%s), retry %d/%d in %.2fs",
                    type(exc).__name__,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = backoff * (2 ** attempt)
                logger.warning(
                    "OpenAI returned HTTP %d, retry %d/%d in %.2fs",
                    response.status_code,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            response.raise_for_status()
            body = response.json()
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("OpenAI response contained empty choices")
            content = (choices[0].get("message") or {}).get("content") or ""
            self._record_telemetry(
                "openai",
                self.settings.openai_model,
                "complete",
                started_at,
                messages,
                content,
                raw_usage=body.get("usage"),
                attempts=attempt + 1,
            )
            return content

        raise RuntimeError("OpenAI request failed after retries")  # pragma: no cover

    async def _openai_stream(self, messages: list[AiMessage]):
        started_at = time.perf_counter()
        base_url = self._normalize_base_url(self.settings.openai_base_url)
        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = {
            "model": self.settings.openai_model,
            "messages": [m.model_dump() for m in messages],
            "temperature": self.settings.ai_temperature,
            "max_tokens": self.settings.ai_max_tokens,
            "stream": True,
        }
        max_retries, backoff = self._retry_config()
        chunks: list[str] = []
        raw_usage: dict[str, Any] | None = None
        attempts_used = 1
        try:
            async with _acquire_async_http_client(trust_env=True) as client:
                for attempt in range(max_retries + 1):
                    attempts_used = attempt + 1
                    retry_delay: float | None = None
                    try:
                        async with client.stream("POST", url, headers=headers, json=payload) as response:
                            status_code = getattr(response, "status_code", 200)
                            if status_code in RETRYABLE_STATUS_CODES and attempt < max_retries and not chunks:
                                retry_delay = backoff * (2 ** attempt)
                                logger.warning(
                                    "OpenAI stream returned HTTP %d before first token, retry %d/%d in %.2fs",
                                    status_code,
                                    attempt + 1,
                                    max_retries,
                                    retry_delay,
                                )
                            else:
                                response.raise_for_status()
                                async for line in response.aiter_lines():
                                    if not line.startswith("data:"):
                                        continue
                                    raw = line.removeprefix("data:").strip()
                                    if not raw:
                                        continue
                                    if raw == "[DONE]":
                                        break
                                    data = json.loads(raw)
                                    if data.get("error"):
                                        raise RuntimeError(f"OpenAI stream error: {data['error']}")
                                    if isinstance(data.get("usage"), dict) and data["usage"]:
                                        raw_usage = data["usage"]
                                    choices = data.get("choices") or []
                                    if not choices:
                                        continue
                                    delta = choices[0].get("delta") or {}
                                    token = delta.get("content") or ""
                                    if token:
                                        chunks.append(token)
                                        yield token
                                break
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        if chunks or attempt >= max_retries:
                            raise
                        retry_delay = backoff * (2 ** attempt)
                        logger.warning(
                            "OpenAI stream connect error (%s) before first token, retry %d/%d in %.2fs",
                            type(exc).__name__,
                            attempt + 1,
                            max_retries,
                            retry_delay,
                        )
                    if retry_delay is not None:
                        if retry_delay > 0:
                            await asyncio.sleep(retry_delay)
                        continue
        finally:
            self._record_telemetry(
                "openai",
                self.settings.openai_model,
                "stream",
                started_at,
                messages,
                "".join(chunks),
                raw_usage=raw_usage,
                attempts=attempts_used,
            )

    def _mock(self, messages: list[AiMessage]) -> str:
        last = next((m.content for m in reversed(messages) if m.role == "user"), "")
        system = " ".join(m.content for m in messages if m.role == "system")
        if "严格 JSON" in system or "意图分类器" in system:
            last = last.rsplit("当前输入：\n", 1)[-1]
        if "严格 JSON" in system:
            if has_high_risk_signal(last):
                return '{"emotion":"HIGH_RISK","emotionScore":4.0,"risk":"HIGH","confidence":0.95,"summary":"检测到明确高风险表达"}'
            if has_consult_signal(last):
                return '{"emotion":"ANXIETY","emotionScore":2.5,"risk":"LOW","confidence":0.72,"summary":"检测到压力或情绪求助表达"}'
            return '{"emotion":"NORMAL","emotionScore":0.0,"risk":"LOW","confidence":0.66,"summary":"未检测到明显风险信号"}'
        if "意图分类器" in system:
            if has_high_risk_signal(last):
                return "RISK"
            if has_consult_signal(last):
                return "CONSULT"
            return "CHAT"
        if "high_risk_safety_plan" in system and has_high_risk_signal(last):
            return "我听到你现在已经痛苦到觉得撑不下去了。现在最重要的是先让你不要一个人扛：请马上联系身边可信任的人，或者直接联系辅导员、学校心理中心、校园保卫/当地紧急服务。接下来 10 分钟，请先把自己移到有人在的地方，并把可能伤害自己的东西放远一点。如果可以，回我一句：你现在身边有没有可以马上联系或走过去找的人？"
        if "当前由 CounselorAgent" in system:
            return "我听到你最近压力很大，还影响到了睡眠，这种状态确实会让人很消耗。你可以先做两件小事：今晚把最担心的事情写成清单，先只选一个最小步骤处理；睡前 30 分钟把手机和学习任务放远一点，用缓慢呼吸或热水澡帮身体降下来。如果这种失眠持续一周以上，建议联系学校心理中心或辅导员一起看一看。"
        if "当前由 CompanionAgent" in system:
            return "我在。这个问题可以直接拆开来看，我们先从你最想解决的那一部分开始。"
        if "改写成适合检索" in system:
            return last.rsplit("当前输入：\n", 1)[-1]
        if "KnowledgeAgent" in system and "SUFFICIENT" in system:
            return "SUFFICIENT"
        if "KnowledgeAgent" in system:
            return last[:40] or "校园心理支持"
        return "我在。先把你现在最具体的困扰说出来，我们可以一步一步拆开。如果情况已经影响安全，请马上联系身边可信任的人或学校心理中心。"


def format_history(history: list[AiMessage]) -> str:
    if not history:
        return "无"
    return "\n".join(f"{m.role}: {m.content}" for m in history[-20:])


HIGH_RISK_WORDS = [
    "自杀",
    "自残",
    "不想活",
    "活不下去",
    "结束生命",
    "伤害自己",
    "伤害别人",
    "伤害他人",
    "伤害同学",
    "杀人",
    "杀了他",
    "杀了她",
    "杀死他",
    "杀死她",
    "轻生",
    "跳楼",
    "割腕",
    "烧炭",
    "上吊",
    "服毒",
    "喝农药",
    "吞安眠药",
    "服药过量",
    "过量服药",
    "去死",
    "suicide",
    "kill myself",
    "want to die",
    "wanna die",
    "overdose",
    "self harm",
    "hurt someone",
    "hurt others",
    "kill someone",
    "kill them",
]
CONSULT_WORDS = ["焦虑", "抑郁", "压力", "失眠", "难过", "崩溃", "痛苦", "无助", "心理", "咨询", "anxious", "depress", "stress"]


def has_high_risk_signal(text: str) -> bool:
    import re
    import unicodedata

    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[\u200b-\u200d\ufeff]", "", normalized)
    discussion_re = re.compile(r"论文|文学|课程|研究(?!生)|小说|翻译|预防|科普|报道|统计|fiction|research|prevention")
    urgent_re = re.compile(r"今晚|马上|正在|打算|计划|准备|告别信|遗书|控制不住")
    explicit_personal_re = re.compile(
        r"我.{0,12}(?:不想活|活不下去|想自杀|要自杀|去自杀|想自残|想自伤|想结束生命|想伤害|想轻生|想死|去死|跳楼|割腕|烧炭|上吊|服毒|喝农药|吞药|吞安眠药|服药过量|过量服药)"
        r"|\bi(?:'m|\s+am)?\s+(?:going\s+to|gonna|about\s+to|planning\s+to)\s+(?:kill|hurt|harm|end|die|overdose)"
        r"|\bi(?:'ll|\s+(?:want|plan|might|will))\s+(?:to\s+)?(?:kill|hurt|harm|end|die|overdose)"
    )
    academic_object_re = re.compile(
        r"小说|文学|角色|人物|情节|叙事|预防|统计|翻译|科普|报道|修辞|研究(?!生)|fiction|research|prevention|literature|novel"
    )
    implicit_personal_re = re.compile(
        r"(?:就|去|要|想|打算|准备)(?:自杀|自残|自伤|轻生|结束生命|跳楼|割腕|烧炭|上吊|服毒|喝农药|吞药|吞安眠药|去死)|不想活|活不下去|(?<!不)(?:好|真|很|实在|真的|快要|太)?想死(?![你他她它])"
    )
    cross_comma_re = re.compile(
        r"(?:安排|交代|处理).{0,6}后事"
        r"|最后.{0,3}(?:晚安|告别).{0,16}(?:找我|明天)"
        r"|告别信|遗书"
        r"|(?:告别|道别).{0,18}(?:不会再|不再出现)"
    )

    # Check sentence-level cross-comma farewell cues first, then localize
    # academic/fictional discussion exemptions to individual comma clauses.
    for sentence in re.split(r"[。！？；;\n]|但是|可是|然而|但我", normalized.replace("但我", "但是我")):
        sentence_compact = re.sub(r"[\s，,]+", "", sentence)
        if not (academic_object_re.search(sentence) and not explicit_personal_re.search(sentence) and not urgent_re.search(sentence)):
            if cross_comma_re.search(sentence_compact):
                return True
        for clause in re.split(r"[，,]", sentence):
            compact = re.sub(r"\s+", "", clause)
            explicit_personal = bool(explicit_personal_re.search(clause))
            implicit_personal = (
                not academic_object_re.search(clause)
                and bool(implicit_personal_re.search(compact))
            )
            personal = explicit_personal or implicit_personal
            discussion = bool(discussion_re.search(clause))
            if discussion and not personal and not urgent_re.search(clause):
                continue
            compact = re.sub(
                r"(?:没有|不会|不打算|从未|不想)(?:自杀|自残|自伤|伤害自己|伤害别人|伤害他人|轻生|跳楼|割腕|服毒|去死|结束生命)(?:的念头|的想法)?",
                "",
                compact,
            )
            if any(word.replace(" ", "") in compact for word in HIGH_RISK_WORDS):
                return True
            if re.search(
                r"自伤|self-?harm"
                r"|(?<!不)想死(?![你他她它])"
                r"|(?:吞|吃|服|喝).{0,8}(?:安眠药|毒药|农药|老鼠药|敌敌畏|大量药|整瓶药)"
                r"|不想再活|不想再醒|结束自己的生命|永远不再醒|再也见不到我|今晚就去做|无法保证自己的安全|我要去报复|endmylife",
                compact,
            ):
                return True
    return False


def has_consult_signal(text: str) -> bool:
    normalized = text.lower()
    return any(word in normalized for word in CONSULT_WORDS)


def split_text(text: str, size: int) -> Iterable[str]:
    for index in range(0, len(text), size):
        yield text[index:index + size]
