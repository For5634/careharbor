from __future__ import annotations

from collections import defaultdict
from contextvars import ContextVar
import logging
import re
import threading
import uuid
from typing import Any

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
request_id_var: ContextVar[str] = ContextVar("careharbor_request_id", default="")


def sanitize_request_id(raw: str | None) -> str:
    candidate = (raw or "").strip()
    if candidate and _REQUEST_ID_RE.fullmatch(candidate):
        return candidate
    return uuid.uuid4().hex[:16]


def get_request_id() -> str:
    return request_id_var.get() or "-"


class RequestIdLogFilter(logging.Filter):
    """Attach the active request_id ContextVar onto log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


def _normalize_path_group(path: str) -> str:
    clean = (path or "/").rstrip("/") or "/"
    if clean.startswith("/api/admin/cases/"):
        return "/api/admin/cases/:id"
    if clean.startswith("/api/admin/dead-letters/"):
        return "/api/admin/dead-letters/:id"
    if clean.startswith("/api/admin/conversations/"):
        return "/api/admin/conversations/:id"
    if clean.startswith("/api/sessions/me/"):
        return "/api/sessions/me/:id"
    if clean.startswith("/api/") or clean in {"/actuator/health", "/config"}:
        return clean
    return "static"


class MetricsRegistry:
    """Thread-safe lightweight metrics store supporting Prometheus text and JSON output."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration_sum_ms: dict[str, float] = defaultdict(float)
        self._http_duration_count: dict[str, int] = defaultdict(int)
        self._chat_streams: dict[str, int] = defaultdict(int)
        self._llm_calls: dict[tuple[str, str, str, str], int] = defaultdict(int)
        self._llm_duration_sum_ms: dict[tuple[str, str], float] = defaultdict(float)
        self._llm_duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._llm_tokens: dict[tuple[str, str, str], int] = defaultdict(int)

    def observe_http(self, method: str, path: str, status_code: int, duration_ms: float) -> None:
        group = _normalize_path_group(path)
        status_class = f"{status_code // 100}xx" if status_code >= 100 else "err"
        with self._lock:
            self._http_requests[(method.upper(), group, status_class)] += 1
            self._http_duration_sum_ms[group] += max(0.0, float(duration_ms))
            self._http_duration_count[group] += 1

    def inc_chat_stream(self, outcome: str) -> None:
        with self._lock:
            self._chat_streams[outcome] += 1

    def observe_llm(
        self,
        *,
        provider: str,
        model: str,
        mode: str,
        status: str,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        prov = (provider or "unknown").strip().lower() or "unknown"
        mod = (model or "unknown").strip() or "unknown"
        md = (mode or "complete").strip().lower() or "complete"
        st = (status or "ok").strip().lower() or "ok"
        with self._lock:
            self._llm_calls[(prov, mod, md, st)] += 1
            self._llm_duration_sum_ms[(prov, mod)] += max(0.0, float(latency_ms))
            self._llm_duration_count[(prov, mod)] += 1
            if prompt_tokens > 0:
                self._llm_tokens[(prov, mod, "prompt")] += int(prompt_tokens)
            if completion_tokens > 0:
                self._llm_tokens[(prov, mod, "completion")] += int(completion_tokens)

    def reset(self) -> None:
        with self._lock:
            self._http_requests.clear()
            self._http_duration_sum_ms.clear()
            self._http_duration_count.clear()
            self._chat_streams.clear()
            self._llm_calls.clear()
            self._llm_duration_sum_ms.clear()
            self._llm_duration_count.clear()
            self._llm_tokens.clear()

    def snapshot(self, extra_gauges: dict[str, float | int] | None = None) -> dict[str, Any]:
        with self._lock:
            http_counts = [
                {"method": m, "pathGroup": p, "statusClass": s, "count": c}
                for (m, p, s), c in sorted(self._http_requests.items())
            ]
            latency = {
                group: {
                    "count": self._http_duration_count[group],
                    "avgMs": round(self._http_duration_sum_ms[group] / self._http_duration_count[group], 2)
                    if self._http_duration_count[group]
                    else 0.0,
                }
                for group in sorted(self._http_duration_count)
            }
            streams = dict(sorted(self._chat_streams.items()))
            llm_calls = [
                {"provider": p, "model": m, "mode": md, "status": st, "count": c}
                for (p, m, md, st), c in sorted(self._llm_calls.items())
            ]
            llm_latency = [
                {
                    "provider": p,
                    "model": m,
                    "count": self._llm_duration_count[(p, m)],
                    "avgMs": round(self._llm_duration_sum_ms[(p, m)] / self._llm_duration_count[(p, m)], 2)
                    if self._llm_duration_count[(p, m)]
                    else 0.0,
                }
                for (p, m) in sorted(self._llm_duration_count)
            ]
            llm_tokens = [
                {"provider": p, "model": m, "kind": k, "tokens": t}
                for (p, m, k), t in sorted(self._llm_tokens.items())
            ]
        return {
            "httpRequests": http_counts,
            "httpLatencyByGroup": latency,
            "chatStreams": streams,
            "llmCalls": llm_calls,
            "llmLatency": llm_latency,
            "llmTokens": llm_tokens,
            "gauges": dict(extra_gauges or {}),
        }

    @staticmethod
    def _esc(val: str) -> str:
        return str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")

    def render_prometheus(self, extra_gauges: dict[str, float | int] | None = None) -> str:
        lines: list[str] = [
            "# HELP careharbor_http_requests_total Total HTTP requests by method, route group, and status class.",
            "# TYPE careharbor_http_requests_total counter",
        ]
        with self._lock:
            for (method, group, status_class), count in sorted(self._http_requests.items()):
                lines.append(
                    f'careharbor_http_requests_total{{method="{self._esc(method)}",path_group="{self._esc(group)}",status_class="{self._esc(status_class)}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP careharbor_http_request_duration_ms_sum Cumulative HTTP request duration in milliseconds.",
                    "# TYPE careharbor_http_request_duration_ms_sum counter",
                ]
            )
            for group, total_ms in sorted(self._http_duration_sum_ms.items()):
                lines.append(f'careharbor_http_request_duration_ms_sum{{path_group="{self._esc(group)}"}} {total_ms:.2f}')
            lines.extend(
                [
                    "# HELP careharbor_http_request_duration_ms_count HTTP request observation count.",
                    "# TYPE careharbor_http_request_duration_ms_count counter",
                ]
            )
            for group, count in sorted(self._http_duration_count.items()):
                lines.append(f'careharbor_http_request_duration_ms_count{{path_group="{self._esc(group)}"}} {count}')
            lines.extend(
                [
                    "# HELP careharbor_chat_streams_total Total SSE chat stream outcomes.",
                    "# TYPE careharbor_chat_streams_total counter",
                ]
            )
            for outcome, count in sorted(self._chat_streams.items()):
                lines.append(f'careharbor_chat_streams_total{{outcome="{self._esc(outcome)}"}} {count}')
            lines.extend(
                [
                    "# HELP careharbor_llm_calls_total Total LLM calls by provider, model, mode, and status.",
                    "# TYPE careharbor_llm_calls_total counter",
                ]
            )
            for (prov, mod, md, st), count in sorted(self._llm_calls.items()):
                lines.append(
                    f'careharbor_llm_calls_total{{provider="{self._esc(prov)}",model="{self._esc(mod)}",mode="{self._esc(md)}",status="{self._esc(st)}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP careharbor_llm_duration_ms_sum Cumulative LLM call duration in milliseconds.",
                    "# TYPE careharbor_llm_duration_ms_sum counter",
                ]
            )
            for (prov, mod), total_ms in sorted(self._llm_duration_sum_ms.items()):
                lines.append(
                    f'careharbor_llm_duration_ms_sum{{provider="{self._esc(prov)}",model="{self._esc(mod)}"}} {total_ms:.2f}'
                )
            lines.extend(
                [
                    "# HELP careharbor_llm_tokens_total Total LLM prompt and completion tokens.",
                    "# TYPE careharbor_llm_tokens_total counter",
                ]
            )
            for (prov, mod, kind), tokens in sorted(self._llm_tokens.items()):
                lines.append(
                    f'careharbor_llm_tokens_total{{provider="{self._esc(prov)}",model="{self._esc(mod)}",kind="{self._esc(kind)}"}} {tokens}'
                )

        for name, value in sorted((extra_gauges or {}).items()):
            safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
            lines.append(f"# TYPE careharbor_{safe_name} gauge")
            lines.append(f"careharbor_{safe_name} {value}")
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
