import threading

from app.core.bootstrap import create_schema
from app.core.config import get_settings
from app.core.database import SessionLocal
from app.core.enums import ToolJobKind, ToolStatus
from app.models.entities import PsychologicalReport, RiskCase
from app.services.tool_governance import ToolGovernanceService, ToolPolicyRegistry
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


def _validate_actor(actor: str) -> str:
    cleaned = (actor or "").strip()
    if not cleaned or len(cleaned) > 80:
        raise RuntimeError("invalid actor")
    return cleaned


def _validate_note(note: str, *, required: bool = False) -> str:
    cleaned = (note or "").strip()
    if required and not cleaned:
        raise RuntimeError("case note cannot be empty")
    if len(cleaned) > 2000:
        raise RuntimeError("case note exceeds 2000 characters")
    return cleaned


@mcp.tool()
def careharbor_excel_report(report_id: int) -> str:
    """Write one psychological risk report into the CareHarbor Excel ledger."""
    _ensure_schema()
    db = SessionLocal()
    try:
        report = db.get(PsychologicalReport, report_id)
        if report is None:
            return f"report {report_id} not found"
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(ToolJobKind.EXCEL_REPORT.value, report)
        if not audit.allowed:
            raise RuntimeError(audit.reason)
        try:
            record = ToolOrchestrationService(db, get_settings()).write_excel(report)
        except Exception as exc:
            db.rollback()
            governance.finish(audit, ToolStatus.FAILED.value, reason=f"{type(exc).__name__}: {exc}")
            raise
        governance.finish(audit, record.status, payload={"recordId": record.id, "filePath": record.file_path})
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
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(ToolJobKind.CASE_CREATE.value, report)
        if not audit.allowed:
            raise RuntimeError(audit.reason)
        try:
            case = ToolOrchestrationService(db, get_settings()).create_case(report)
        except Exception as exc:
            db.rollback()
            governance.finish(audit, ToolStatus.FAILED.value, reason=f"{type(exc).__name__}: {exc}")
            raise
        governance.finish(audit, ToolStatus.SUCCESS.value, payload={"caseId": case.id, "status": case.status})
        return f"success: caseId={case.id}, reportId={case.report_id}, status={case.status}"
    finally:
        db.close()


@mcp.tool()
def careharbor_alert_send(case_id: int) -> str:
    """Send or record the counselor alert for one CareHarbor risk case."""
    _ensure_schema()
    db = SessionLocal()
    try:
        case = db.get(RiskCase, case_id)
        if case is None:
            return f"case {case_id} not found"
        report = db.get(PsychologicalReport, case.report_id)
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(ToolJobKind.ALERT_SEND.value, report, extra_payload={"caseId": case_id})
        if not audit.allowed:
            raise RuntimeError(audit.reason)
        try:
            record = ToolOrchestrationService(db, get_settings()).send_case_alert(case)
        except Exception as exc:
            db.rollback()
            governance.finish(audit, ToolStatus.FAILED.value, reason=f"{type(exc).__name__}: {exc}")
            raise
        governance.finish(audit, record.status, payload={"caseId": case_id, "recordId": record.id, "status": record.status})
        return f"{record.status}: caseId={case_id}, {record.channel} -> {record.recipient}: {record.message}"
    finally:
        db.close()


@mcp.tool()
def careharbor_alert_ack(case_id: int, actor: str, note: str = "") -> str:
    """Mark a CareHarbor risk case as acknowledged by a counselor or administrator."""
    _ensure_schema()
    db = SessionLocal()
    try:
        clean_actor = _validate_actor(actor)
        clean_note = _validate_note(note, required=False)
        case_row = db.get(RiskCase, case_id)
        report = db.get(PsychologicalReport, case_row.report_id) if case_row is not None else None
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(
            "ALERT_ACK",
            report,
            policy_override="mcp_case_ack",
            extra_payload={"caseId": case_id, "actor": clean_actor},
        )
        case = ToolOrchestrationService(db, get_settings()).acknowledge_case(case_id, clean_actor, clean_note)
        governance.finish(audit, ToolStatus.SUCCESS.value, payload={"caseId": case.id, "status": case.status})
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
        clean_actor = _validate_actor(actor)
        clean_note = _validate_note(note, required=True)
        case_row = db.get(RiskCase, case_id)
        report = db.get(PsychologicalReport, case_row.report_id) if case_row is not None else None
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(
            "CASE_NOTE_ADD",
            report,
            policy_override="mcp_case_note",
            extra_payload={"caseId": case_id, "actor": clean_actor},
        )
        record = ToolOrchestrationService(db, get_settings()).add_case_note(case_id, clean_actor, clean_note)
        governance.finish(audit, ToolStatus.SUCCESS.value, payload={"caseId": record.case_id, "noteId": record.id})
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
        governance = ToolGovernanceService(db)
        audit = governance.start_direct(ToolJobKind.RISK_ALERT.value, report)
        if not audit.allowed:
            raise RuntimeError(audit.reason)
        try:
            record = ToolOrchestrationService(db, get_settings()).notify(report)
        except Exception as exc:
            db.rollback()
            governance.finish(audit, ToolStatus.FAILED.value, reason=f"{type(exc).__name__}: {exc}")
            raise
        governance.finish(audit, record.status, payload={"recordId": record.id, "status": record.status})
        return f"{record.status}: {record.channel} -> {record.recipient}: {record.message}"
    finally:
        db.close()


if __name__ == "__main__":
    mcp.run()
