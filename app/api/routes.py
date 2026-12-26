from typing import Annotated
from pathlib import Path
from starlette.concurrency import run_in_threadpool

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.agents.factory import agent_framework_status
from app.agents.runtime import AgentRuntimeService
from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import authenticate_credentials, create_access_token, current_user, require_admin
from app.models.entities import RiskCase, UserAccount
from app.schemas.dtos import (
    AuthLoginRequest,
    CaseAckRequest,
    CaseNoteCreateRequest,
    CaseNoteResponse,
    ChatRequest,
    KnowledgeIngestRequest,
    KnowledgeIngestResponse,
    RiskCaseResponse,
    StudentReportResponse,
    ToolJobResponse,
    authority,
)
from app.services.chat import ChatService
from app.services.knowledge import KnowledgeService
from app.services.model_assets import finetuned_model_status
from app.services.report import ReportService
from app.services.skills import CareHarborSkillLibrary
from app.services.tool_queue import ToolJobConflictError, ToolQueueService
from app.services.tools import ToolOrchestrationService

router = APIRouter()


@router.get("/actuator/health")
def health():
    return {"status": "UP"}


@router.get("/config")
def app_config():
    return {"status": "ok", "app": "CareHarbor", "version": "0.1.0"}


@router.get("/api/demo/info")
def demo_info():
    settings = get_settings()
    if not settings.demo_quick_login or settings.is_production:
        return {"enabled": False}
    return {
        "enabled": True,
        "environment": settings.app_environment,
        "accounts": {
            "student": {
                "username": settings.bootstrap_student_username,
                "password": settings.bootstrap_student_password,
            },
            "admin": {
                "username": settings.bootstrap_admin_username,
                "password": settings.bootstrap_admin_password,
            },
        },
    }


@router.get("/api/profile")
def profile(user: Annotated[UserAccount, Depends(current_user)]):
    return _profile(user)


@router.post("/api/auth/login")
def login(request: AuthLoginRequest, db: Annotated[Session, Depends(get_db)]):
    user = authenticate_credentials(request.username, request.password, db)
    settings = get_settings()
    return {
        "accessToken": create_access_token(user, settings),
        "tokenType": "Bearer",
        "expiresIn": max(60, settings.auth_token_ttl_seconds),
        "profile": _profile(user),
    }


def _profile(user: UserAccount) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "displayName": user.display_name,
        "roles": [authority(role) for role in user.roles],
    }


@router.post("/api/chat/stream")
async def chat_stream(
    request: ChatRequest,
    user: Annotated[UserAccount, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    if "ROLE_ADMIN" in user.roles or "ROLE_USER" not in user.roles:
        raise HTTPException(403, "管理员账号只能查看后台记录，不能发起学生对话。")
    service = ChatService(db, get_settings())
    return StreamingResponse(service.stream_chat(user, request), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/api/agent/status")
def agent_status(user: Annotated[UserAccount, Depends(current_user)]):
    settings = get_settings()
    provider = settings.ai_provider.lower()
    model = settings.ollama_model if provider == "ollama" else settings.openai_model if provider == "openai" else "mock"
    if "ROLE_ADMIN" not in user.roles:
        return {"provider": provider, "model": model, "realModelEnabled": provider in {"ollama", "openai"}}
    framework = agent_framework_status(settings)
    return {
        "provider": provider,
        "model": model,
        "realModelEnabled": provider in {"ollama", "openai"},
        "agentFramework": framework,
        "finetunedModel": finetuned_model_status(settings),
        "agents": [
            {"name": "CoordinatorAgent", "status": "READY", "description": "维护任务板、预算、安全门槛、冲突仲裁和最终采纳"},
            {"name": "UnderstandingAgent", "status": "READY", "description": "独立理解用户输入，发布 intent artifact"},
            {"name": "SafetyAgent", "status": "READY", "description": "独立风险评估、SAFETY_OVERRIDE 和候选回复安全审查"},
            {"name": "ContextAgent", "status": "READY", "description": "独立记忆视图、RAG 检索和 skill 上下文聚合"},
            {"name": "ResponseAgent", "status": "READY", "description": "根据黑板 artifact 发布候选回复方案"},
        ],
        "skills": CareHarborSkillLibrary.status_items(),
        "runtimeHarness": {
            "name": "CareHarborAgentHarness",
            "status": "READY",
            "description": "统一管理单轮 Agent run 的输入脱敏、上下文注入、风险报告、工具计划和 trace 输出",
        },
        "loop": {
            "type": "event-driven-multi-agent" if framework["active"] == "event_driven_multi_agent" else "bounded-agent-loop",
            "maxSteps": AgentRuntimeService.max_steps,
            "scheduler": "claim-based-actor-runtime" if framework["active"] == "event_driven_multi_agent" else "langgraph-controller" if framework["active"] == "langgraph" else "custom-runtime",
        },
        "collaboration": {
            "scheduler": "claim-based",
            "state": "append-only-blackboard",
            "messageBus": "per-agent inbox over shared mailbox",
            "fixedWorkflow": False,
            "agentIsolation": {
                "prompt": "per-agent system prompt",
                "memory": "per-agent private Redis key",
                "model": "per-agent model profile",
                "tools": "per-agent tool permissions",
            },
        },
    }


@router.get("/api/reports/me", response_model=list[StudentReportResponse])
def my_reports(user: Annotated[UserAccount, Depends(current_user)], db: Annotated[Session, Depends(get_db)]):
    return [StudentReportResponse(sessionId=row.sessionId, createdAt=row.createdAt)
            for row in ReportService(db).latest_reports(user.id)]


@router.get("/api/admin/reports")
def admin_reports(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).latest_reports()


@router.get("/api/admin/excel-records")
def admin_excel(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).excel_records()


@router.get("/api/admin/excel/download")
def admin_excel_download(_: Annotated[UserAccount, Depends(require_admin)]):
    settings = get_settings()
    path = Path(settings.excel_path)
    if not path.is_file():
        raise HTTPException(404, "Excel 风险台账文件尚未生成")
    return FileResponse(
        path=path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=path.name,
    )


@router.get("/api/admin/alerts")
def admin_alerts(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).alert_records()


@router.get("/api/admin/cases")
def admin_cases(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).risk_cases()


@router.post("/api/admin/cases/{case_id}/ack", response_model=RiskCaseResponse)
def admin_ack_case(
    case_id: int,
    admin: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    request: CaseAckRequest = Body(default_factory=CaseAckRequest),
):
    if db.get(RiskCase, case_id) is None:
        raise HTTPException(404, f"未找到个案 #{case_id}")
    case = ToolOrchestrationService(db, get_settings()).acknowledge_case(case_id, admin.username, request.note)
    return RiskCaseResponse(
        id=case.id,
        reportId=case.report_id,
        riskLevel=case.risk_level,
        status=case.status,
        owner=case.owner,
        summary=case.summary,
        handoffSummary=case.handoff_summary,
        acknowledgedBy=case.acknowledged_by,
        acknowledgedAt=case.acknowledged_at,
        createdAt=case.created_at,
        updatedAt=case.updated_at,
    )


@router.get("/api/admin/cases/{case_id}/notes")
def admin_case_notes(case_id: int, _: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).case_notes(case_id)


@router.post("/api/admin/cases/{case_id}/notes", response_model=CaseNoteResponse)
def admin_add_case_note(
    case_id: int,
    request: CaseNoteCreateRequest,
    admin: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
):
    if not request.note.strip():
        raise HTTPException(422, "跟进记录不能为空")
    if db.get(RiskCase, case_id) is None:
        raise HTTPException(404, f"未找到个案 #{case_id}")
    record = ToolOrchestrationService(db, get_settings()).add_case_note(case_id, admin.username, request.note)
    return CaseNoteResponse(
        id=record.id,
        caseId=record.case_id,
        actor=record.actor,
        note=record.note,
        createdAt=record.created_at,
    )


@router.get("/api/admin/tool-jobs")
def admin_tool_jobs(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).tool_jobs()


@router.get("/api/admin/dead-letters")
def admin_dead_letters(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).dead_letters()


@router.post("/api/admin/dead-letters/{dlq_id}/retry", response_model=ToolJobResponse)
def admin_retry_dead_letter(
    dlq_id: int,
    admin: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
):
    try:
        job = ToolQueueService(db, get_settings()).retry_dead_letter(dlq_id, admin.username)
    except LookupError as exc:
        raise HTTPException(404, f"未找到死信记录 #{dlq_id}") from exc
    except ToolJobConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    return ToolJobResponse(
        id=job.id,
        reportId=job.report_id,
        kind=job.kind,
        status=job.status,
        attempts=job.attempts,
        maxAttempts=job.max_attempts,
        dependsOnJobId=job.depends_on_job_id,
        runAfter=job.run_after,
        lastError=job.last_error,
        createdAt=job.created_at,
        updatedAt=job.updated_at,
    )


@router.get("/api/admin/agent-traces")
def admin_agent_traces(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).agent_run_traces()


@router.get("/api/admin/tool-audits")
def admin_tool_audits(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return ReportService(db).tool_audits()


@router.get("/api/admin/conversations/{session_id}")
def admin_conversation(session_id: str, _: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    try:
        return ReportService(db).conversation(session_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


def _validate_source(source: str):
    if (not source.strip() or source != source.strip() or len(source) > 240
            or any(c in source for c in "/\\:") or any(ord(c) < 32 for c in source)
            or source in {".", ".."}):
        raise HTTPException(422, "无效知识来源")
    if (Path(__file__).resolve().parents[1] / "knowledge" / source).is_file():
        raise HTTPException(409, "内置文档不能由上传覆盖")


@router.post("/api/admin/knowledge")
def ingest_knowledge(
    request: KnowledgeIngestRequest,
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
):
    _validate_source(request.source)
    try:
        chunks = KnowledgeService(db, get_settings()).ingest(request.source, request.content)
    except ValueError as exc:
        raise HTTPException(422, "无效知识内容") from exc
    return KnowledgeIngestResponse(source=request.source, chunks=chunks)


@router.get("/api/admin/knowledge/status")
def knowledge_status(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    return KnowledgeService(db, get_settings()).status()


@router.post("/api/admin/knowledge/rebuild-vector")
def rebuild_knowledge_vector(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    try:
        indexed = KnowledgeService(db, get_settings()).rebuild_vector_index()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"indexedChunks": indexed}


@router.post("/api/admin/knowledge/backup")
def backup_knowledge_vector(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    try:
        snapshot = KnowledgeService(db, get_settings()).backup_vector_index()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"snapshot": snapshot}


@router.post("/api/admin/knowledge/file")
async def ingest_file(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    file: UploadFile = File(...),
):
    _validate_source(file.filename or "")
    limit = 5 * 1024**2
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "文件不能超过 5 MiB")
    try:
        chunks = await run_in_threadpool(KnowledgeService(db, get_settings()).ingest_file, file.filename, data)
    except ValueError as exc:
        raise HTTPException(422, "请上传有效的 PDF 或 UTF-8 Markdown 文件") from exc
    return KnowledgeIngestResponse(source=file.filename or "uploaded-file", chunks=chunks)
