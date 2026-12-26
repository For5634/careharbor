import threading

from app.core.bootstrap import create_schema
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.models.entities import PsychologicalReport
from app.services.tool_governance import ToolPolicyRegistry
from app.core.enums import ToolJobKind
from app.services.tools import ToolOrchestrationService

try:
    from mcp.server.mcpserver import MCPServer as _McpServer
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP as _McpServer
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("请先安装 requirements.txt 中的 mcp 依赖") from exc


mcp = _McpServer("careharbor-python-tools")
_SCHEMA_LOCK = threading.Lock()
_SCHEMA_INITIALIZED = False


def _ensure_schema() -> None:
    global _SCHEMA_INITIALIZED
    if _SCHEMA_INITIALIZED:
        return
    with _SCHEMA_LOCK:
        if not _SCHEMA_INITIALIZED:
            create_schema()
            _SCHEMA_INITIALIZED = True


def _require(kind, report):
    allowed, reason, _ = ToolPolicyRegistry.authorize(kind.value, report)
    if not allowed:
        raise RuntimeError(reason)


@mcp.tool()
def careharbor_excel_report(report_id: int) -> str:
    """Write one psychological risk report into the CareHarbor Excel ledger."""
    _ensure_schema()
    db = SessionLocal()
    try:
        report = db.get(PsychologicalReport, report_id)
        if report is None:
            return f"report {report_id} not found"
        record = ToolOrchestrationService(db, get_settings()).write_excel(report)
        return f"success: {record.file_path}"
    finally:
        db.close()


@mcp.tool()
def careharbor_case_create(report_id: int) -> str:
    """Create or return the active CareHarbor risk case for one psychological report."""
    _ensure_schema()
    db = SessionLocal()
    try:
        report = db.get(PsychologicalReport, report_id)
        if report is None:
            return f"report {report_id} not found"
        _require(ToolJobKind.CASE_CREATE, report)
        case = ToolOrchestrationService(db, get_settings()).create_case(report)
        return f"success: caseId={case.id}, reportId={case.report_id}, status={case.status}"
    finally:
        db.close()


@mcp.tool()
def careharbor_alert_send(case_id: int) -> str:
    """Send or record the counselor alert for one CareHarbor risk case."""
    _ensure_schema()
    db = SessionLocal()
    try:
        from app.models.entities import RiskCase

        case = db.get(RiskCase, case_id)
        if case is None:
            return f"case {case_id} not found"
        _require(ToolJobKind.ALERT_SEND, db.get(PsychologicalReport, case.report_id))
        record = ToolOrchestrationService(db, get_settings()).send_case_alert(case)
        return f"{record.status}: caseId={case_id}, {record.channel} -> {record.recipient}: {record.message}"
    finally:
        db.close()


@mcp.tool()
def careharbor_alert_ack(case_id: int, actor: str, note: str = "") -> str:
    """Mark a CareHarbor risk case as acknowledged by a counselor or administrator."""
    _ensure_schema()
    db = SessionLocal()
    try:
        case = ToolOrchestrationService(db, get_settings()).acknowledge_case(case_id, actor, note)
        return f"success: caseId={case.id}, status={case.status}, acknowledgedBy={case.acknowledged_by}"
    except RuntimeError as exc:
        return str(exc)
    finally:
        db.close()


@mcp.tool()
def careharbor_case_note_add(case_id: int, actor: str, note: str) -> str:
    """Append a follow-up note to a CareHarbor risk case."""
    _ensure_schema()
    db = SessionLocal()
    try:
        record = ToolOrchestrationService(db, get_settings()).add_case_note(case_id, actor, note)
        return f"success: noteId={record.id}, caseId={record.case_id}"
    except RuntimeError as exc:
        return str(exc)
    finally:
        db.close()


@mcp.tool()
def careharbor_alert_notify(report_id: int) -> str:
    """Send a high-risk alert email and record the notification result for one psychological report."""
    _ensure_schema()
    db = SessionLocal()
    try:
        report = db.get(PsychologicalReport, report_id)
        if report is None:
            return f"report {report_id} not found"
        _require(ToolJobKind.RISK_ALERT, report)
        record = ToolOrchestrationService(db, get_settings()).notify(report)
        return f"{record.status}: {record.channel} -> {record.recipient}: {record.message}"
    finally:
        db.close()


if __name__ == "__main__":
    mcp.run()
