from __future__ import annotations

import os
import re
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from app.core.config import Settings
from app.core.enums import RiskLevel


class McpToolError(RuntimeError):
    pass


_ALLOWED_SUBPROCESS_ENV_KEYS = frozenset({
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TZ",
    "SYSTEMROOT",
    "COMSPEC",
    "TMP",
    "TEMP",
    "TMPDIR",
    "DATABASE_URL",
    "EXCEL_PATH",
    "APP_ENVIRONMENT",
    "TOOL_QUEUE_ENABLED",
})
_ALLOWED_SUBPROCESS_ENV_PREFIXES = ("SMTP_", "ALERT_EMAIL_", "TOOL_QUEUE_")


def _build_mcp_subprocess_env(project_root) -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key in _ALLOWED_SUBPROCESS_ENV_KEYS or key.startswith(_ALLOWED_SUBPROCESS_ENV_PREFIXES):
            env[key] = value
    python_path = os.environ.get("PYTHONPATH")
    env["PYTHONPATH"] = str(project_root) if not python_path else f"{project_root}{os.pathsep}{python_path}"
    return env


class CareHarborMcpToolClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def handle_report(self, report_id: int, risk_level: str | None) -> list[str]:
        try:
            async with self._session() as session:
                results = []
                case_id = None
                first_error: Exception | None = None
                if risk_level in {RiskLevel.MEDIUM.value, RiskLevel.HIGH.value}:
                    try:
                        case_result = await self._call_tool(session, "careharbor_case_create", {"report_id": report_id})
                        results.append(case_result)
                        case_id = self._extract_case_id(case_result)
                    except Exception as exc:
                        first_error = exc
                if risk_level == RiskLevel.HIGH.value and first_error is None:
                    if case_id is None:
                        first_error = McpToolError("高风险报告已创建，但无法解析 caseId，预警未发送")
                    else:
                        try:
                            results.append(await self._call_tool(session, "careharbor_alert_send", {"case_id": case_id}))
                        except Exception as exc:
                            first_error = exc
                try:
                    results.append(await self._call_tool(session, "careharbor_excel_report", {"report_id": report_id}))
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                if first_error is not None:
                    raise first_error
                return results
        except McpToolError:
            raise
        except Exception as exc:
            raise McpToolError(f"MCP 工具调用异常：{type(exc).__name__}: {exc}") from exc

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[Any]:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise McpToolError("缺少 mcp 依赖，无法通过 MCP 调用 CareHarbor 工具") from exc

        project_root = self.settings.project_root
        env = _build_mcp_subprocess_env(project_root)

        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.mcp_tools.server"],
            env=env,
            cwd=str(project_root),
        )
        async with stdio_client(server) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    async def _call_tool(self, session: Any, name: str, arguments: dict[str, Any]) -> str:
        result = await session.call_tool(name, arguments=arguments)
        message = self._result_message(result)
        if getattr(result, "isError", False) or not message.startswith(("success:", "SUCCESS:", "SIMULATED:")):
            raise McpToolError(f"{name} 调用失败：{message}")
        return message

    def _result_message(self, result: Any) -> str:
        parts = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            parts.append(text if text is not None else str(item))
        if parts:
            return "\n".join(parts)
        structured = getattr(result, "structuredContent", None)
        return str(structured if structured is not None else result)

    def _extract_case_id(self, message: str) -> int | None:
        match = re.search(r"caseId=(\d+)", message)
        return int(match.group(1)) if match else None
