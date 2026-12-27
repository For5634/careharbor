from typing import Annotated
from pathlib import Path
from filelock import FileLock
from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.agents.factory import agent_framework_status
from app.agents.runtime import AgentRuntimeService
from app.core.config import get_settings
from app.core.database import get_db
from app.core.enums import ToolJobStatus
from app.core.observability import METRICS
from app.core.security import (
    authenticate_credentials,
    client_ip_from_request,
    create_access_token,
    current_user,
    hash_password,
    require_admin,
    revoke_access_token,
    validate_new_password,
    verify_password,
)
from app.models.entities import (
    ChatMessage,
    ChatSession,
    DeadLetterRecord,
    RiskCase,
    ToolJob,
    UserAccount,
)
from app.schemas.dtos import (
    AuthLoginRequest,
    CaseAckRequest,
    CaseNoteCreateRequest,
    CaseNoteResponse,
    ChatRequest,
    ConversationMessageResponse,
    ConversationResponse,
    KnowledgeIngestRequest,
    KnowledgeIngestResponse,
    PasswordChangeRequest,
    RiskCaseResponse,
    StudentReportResponse,
    StudentSessionSummaryResponse,
    ToolJobResponse,
    UserAccountResponse,
    UserCreateRequest,
    authority,
)
from app.services.chat import ChatService, managed_chat_stream
from app.services.knowledge import KnowledgeService
from app.services.model_assets import finetuned_model_status
from app.services.report import ReportService
from app.services.skills import CareHarborSkillLibrary
from app.services.tool_queue import ToolJobConflictError, ToolQueueService
from app.services.tools import EXCEL_WRITE_LOCK, ToolOrchestrationService
from app.services.vector_store import VectorStoreUnavailable

router = APIRouter()


@router.get("/actuator/health")
def health(request: Request, db: Annotated[Session, Depends(get_db)]):
    settings = get_settings()
    checks: dict[str, str] = {}
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "UP"
    except Exception:
        db_ok = False
        checks["database"] = "DOWN"

    worker = getattr(getattr(request, "app", None), "state", None)
    worker = getattr(worker, "tool_queue_worker", None)
    if not settings.tool_queue_enabled:
        checks["toolQueueWorker"] = "DISABLED"
    elif worker is None:
        checks["toolQueueWorker"] = "NOT_ATTACHED"
    else:
        dispatcher = getattr(worker, "dispatcher", None)
        checks["toolQueueWorker"] = "UP" if (dispatcher is not None and dispatcher.is_alive()) else "STOPPED"

    if not db_ok:
        return JSONResponse(status_code=503, content={"status": "DOWN", "checks": checks})
    return {"status": "UP", "checks": checks}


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
def login(request: AuthLoginRequest, http_request: Request, db: Annotated[Session, Depends(get_db)]):
    settings = get_settings()
    user = authenticate_credentials(
        request.username,
        request.password,
        db,
        client_ip=client_ip_from_request(http_request, settings),
    )
    return {
        "accessToken": create_access_token(user, settings),
        "tokenType": "Bearer",
        "expiresIn": max(60, settings.auth_token_ttl_seconds),
        "profile": _profile(user),
    }


@router.post("/api/auth/logout")
def logout(http_request: Request, _: Annotated[UserAccount, Depends(current_user)]):
    header = http_request.headers.get("authorization", "")
    revoked = False
    if header.lower().startswith("bearer "):
        revoked = revoke_access_token(header.split(" ", 1)[1], get_settings())
    return {"status": "ok", "revoked": revoked}


@router.post("/api/auth/change-password")
def change_password(
    request: PasswordChangeRequest,
    http_request: Request,
    user: Annotated[UserAccount, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    settings = get_settings()
    if not verify_password(request.currentPassword, user.password_hash):
        raise HTTPException(400, "当前密码不正确")
    if request.newPassword == request.currentPassword:
        raise HTTPException(422, "新密码不能与当前密码相同")
    validate_new_password(request.newPassword, settings)
    user.password_hash = hash_password(request.newPassword)
    db.add(user)
    db.commit()
    db.refresh(user)
    header = http_request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        revoke_access_token(header.split(" ", 1)[1], settings)
    return {
        "status": "ok",
        "accessToken": create_access_token(user, settings),
        "tokenType": "Bearer",
        "expiresIn": max(60, settings.auth_token_ttl_seconds),
    }


def _profile(user: UserAccount) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "displayName": user.display_name,
        "roles": [authority(role) for role in user.roles],
    }


def _ensure_student_only(user: UserAccount) -> None:
    if "ROLE_ADMIN" in user.roles or "ROLE_USER" not in user.roles:
        raise HTTPException(403, "管理员账号只能查看后台记录，不能发起学生对话。")


@router.get("/api/sessions/me", response_model=list[StudentSessionSummaryResponse])
def my_sessions(
    user: Annotated[UserAccount, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(30, ge=1, le=100),
):
    _ensure_student_only(user)
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
        .limit(limit)
        .all()
    )
    if not sessions:
        return []
    counts = dict(
        db.query(ChatMessage.session_id, func.count(ChatMessage.id))
        .filter(ChatMessage.session_id.in_([s.id for s in sessions]))
        .group_by(ChatMessage.session_id)
        .all()
    )
    return [
        StudentSessionSummaryResponse(
            sessionId=sess.public_id,
            title=sess.title,
            messageCount=int(counts.get(sess.id, 0)),
            createdAt=sess.created_at,
            updatedAt=sess.updated_at,
        )
        for sess in sessions
    ]


@router.get("/api/sessions/me/{session_id}", response_model=ConversationResponse)
def my_session_detail(
    session_id: str,
    user: Annotated[UserAccount, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    _ensure_student_only(user)
    session = (
        db.query(ChatSession)
        .filter(ChatSession.public_id == session_id, ChatSession.user_id == user.id)
        .first()
    )
    if session is None:
        raise HTTPException(404, "未找到该会话")
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session.id, ChatMessage.user_id == user.id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    return ConversationResponse(
        sessionId=session.public_id,
        title=session.title,
        messages=[
            ConversationMessageResponse(role=m.role, content=m.content, createdAt=m.created_at)
            for m in messages
        ],
    )


@router.post("/api/chat/stream")
async def chat_stream(
    request: ChatRequest,
    user: Annotated[UserAccount, Depends(current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    _ensure_student_only(user)
    bind = db.get_bind()
    user_id = user.id
    settings = get_settings()
    return StreamingResponse(
        managed_chat_stream(bind, user_id, request, settings),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _agents_for_framework(active_framework: str) -> list[dict[str, str]]:
    if active_framework == "event_driven_multi_agent":
        return [
            {"name": "CoordinatorAgent", "status": "READY", "description": "维护任务板、预算、安全门槛、冲突仲裁和最终采纳"},
            {"name": "UnderstandingAgent", "status": "READY", "description": "独立理解用户输入，发布 intent artifact"},
            {"name": "SafetyAgent", "status": "READY", "description": "独立风险评估、SAFETY_OVERRIDE 和候选回复安全审查"},
            {"name": "ContextAgent", "status": "READY", "description": "独立记忆视图、RAG 检索和 skill 上下文聚合"},
            {"name": "ResponseAgent", "status": "READY", "description": "根据黑板 artifact 发布候选回复方案"},
        ]
    return [
        {"name": "MemoryAgent", "status": "READY", "description": "校验并压缩会话历史，产出学生安全记忆摘要"},
        {"name": "SupervisorAgent", "status": "READY", "description": "完成 CHAT / CONSULT / RISK 意图路由"},
        {"name": "RiskGuardianAgent", "status": "READY", "description": "独立心理风险评估与意图安全仲裁"},
        {"name": "KnowledgeAgent", "status": "READY", "description": "改写查询并执行混合检索与置信度门禁"},
        {"name": "CompanionAgent", "status": "READY", "description": "处理日常学习与校园陪伴对话规划"},
        {"name": "CounselorAgent", "status": "READY", "description": "整合 RAG 证据与心理辅导 Skill 规划支持回复"},
    ]


@router.get("/api/agent/status")
def agent_status(user: Annotated[UserAccount, Depends(current_user)]):
    settings = get_settings()
    provider = settings.ai_provider.lower()
    model = settings.ollama_model if provider == "ollama" else settings.openai_model if provider == "openai" else "mock"
    if "ROLE_ADMIN" not in user.roles:
        return {"provider": provider, "model": model, "realModelEnabled": provider in {"ollama", "openai"}}
    framework = agent_framework_status(settings)
    is_event_driven = framework["active"] == "event_driven_multi_agent"
    return {
        "provider": provider,
        "model": model,
        "realModelEnabled": provider in {"ollama", "openai"},
        "agentFramework": framework,
        "finetunedModel": finetuned_model_status(settings),
        "agents": _agents_for_framework(framework["active"]),
        "skills": CareHarborSkillLibrary.status_items(),
        "runtimeHarness": {
            "name": "CareHarborAgentHarness",
            "status": "READY",
            "description": "统一管理单轮 Agent run 的输入脱敏、上下文注入、风险报告、工具计划和 trace 输出",
        },
        "loop": {
            "type": "event-driven-multi-agent" if is_event_driven else "bounded-agent-loop",
            "maxSteps": AgentRuntimeService.max_steps,
            "scheduler": "claim-based-actor-runtime" if is_event_driven else "langgraph-controller" if framework["active"] == "langgraph" else "custom-runtime",
        },
        "collaboration": {
            "scheduler": "claim-based" if is_event_driven else framework["active"],
            "state": "append-only-blackboard" if is_event_driven else "bounded-agent-context",
            "messageBus": "per-agent inbox over shared mailbox" if is_event_driven else "controller-routed",
            "fixedWorkflow": not is_event_driven,
            "agentIsolation": {
                "prompt": "per-agent system prompt",
                "memory": "per-agent private Redis key" if is_event_driven else "shared verified session memory",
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
def admin_reports(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    riskLevel: str | None = Query(None),
    intent: str | None = Query(None),
):
    return ReportService(db).latest_reports(limit=limit, offset=offset, risk_level=riskLevel, intent=intent)


@router.get("/api/admin/excel-records")
def admin_excel(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
):
    return ReportService(db).excel_records(limit=limit, offset=offset, status=status)


@router.get("/api/admin/excel/download")
def admin_excel_download(_: Annotated[UserAccount, Depends(require_admin)]):
    settings = get_settings()
    path = Path(settings.excel_path)
    if not path.is_file():
        raise HTTPException(404, "Excel 风险台账文件尚未生成")
    with EXCEL_WRITE_LOCK, FileLock(str(path) + ".lock", timeout=30):
        if not path.is_file():
            raise HTTPException(404, "Excel 风险台账文件尚未生成")
        content = path.read_bytes()
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{path.name}"'},
    )


@router.get("/api/admin/alerts")
def admin_alerts(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
):
    return ReportService(db).alert_records(limit=limit, offset=offset, status=status)


@router.get("/api/admin/cases")
def admin_cases(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    riskLevel: str | None = Query(None),
    status: str | None = Query(None),
):
    return ReportService(db).risk_cases(limit=limit, offset=offset, risk_level=riskLevel, status=status)


@router.post("/api/admin/cases/{case_id}/ack", response_model=RiskCaseResponse)
def admin_ack_case(
    case_id: int,
    admin: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    request: CaseAckRequest = Body(default_factory=CaseAckRequest),
):
    try:
        case = ToolOrchestrationService(db, get_settings()).acknowledge_case(case_id, admin.username, request.note)
    except LookupError as exc:
        raise HTTPException(404, f"未找到个案 #{case_id}") from exc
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
    if db.get(RiskCase, case_id) is None:
        raise HTTPException(404, f"未找到个案 #{case_id}")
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
    try:
        record = ToolOrchestrationService(db, get_settings()).add_case_note(case_id, admin.username, request.note)
    except LookupError as exc:
        raise HTTPException(404, f"未找到个案 #{case_id}") from exc
    return CaseNoteResponse(
        id=record.id,
        caseId=record.case_id,
        actor=record.actor,
        note=record.note,
        createdAt=record.created_at,
    )


@router.get("/api/admin/users", response_model=list[UserAccountResponse])
def admin_list_users(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    users = db.query(UserAccount).order_by(UserAccount.id.asc()).offset(offset).limit(limit).all()
    return [
        UserAccountResponse(
            id=u.id,
            username=u.username,
            displayName=u.display_name,
            roles=u.roles,
            createdAt=u.created_at,
        )
        for u in users
    ]


@router.post("/api/admin/users", response_model=UserAccountResponse, status_code=201)
def admin_create_user(
    request: UserCreateRequest,
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
):
    settings = get_settings()
    validate_new_password(request.password, settings)
    username = request.username.strip()
    if db.query(UserAccount.id).filter(UserAccount.username == username).first() is not None:
        raise HTTPException(409, f"账号 {username} 已存在")
    account = UserAccount(
        username=username,
        display_name=request.displayName.strip(),
        password_hash=hash_password(request.password),
    )
    account.roles = {"ROLE_ADMIN", "ROLE_USER"} if request.role == "admin" else {"ROLE_USER"}
    db.add(account)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, f"账号 {username} 已存在") from exc
    db.refresh(account)
    return UserAccountResponse(
        id=account.id,
        username=account.username,
        displayName=account.display_name,
        roles=account.roles,
        createdAt=account.created_at,
    )


@router.get("/api/admin/metrics")
def admin_metrics(
    http_request: Request,
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    format: str | None = Query(None),
):
    job_counts = dict(
        db.query(ToolJob.status, func.count(ToolJob.id))
        .group_by(ToolJob.status)
        .all()
    )
    dlq_count = int(db.query(func.count(DeadLetterRecord.id)).scalar() or 0)
    gauges = {
        "tool_queue_pending": int(job_counts.get(ToolJobStatus.PENDING.value, 0)),
        "tool_queue_running": int(job_counts.get(ToolJobStatus.RUNNING.value, 0)),
        "tool_queue_dead": int(job_counts.get(ToolJobStatus.DEAD.value, 0)),
        "tool_dead_letters_total": dlq_count,
    }
    want_json = (format or "").strip().lower() == "json" or (
        not format and "application/json" in http_request.headers.get("accept", "").lower()
    )
    if want_json:
        return METRICS.snapshot(extra_gauges=gauges)
    return PlainTextResponse(
        content=METRICS.render_prometheus(extra_gauges=gauges),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/api/admin/tool-jobs")
def admin_tool_jobs(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
):
    return ReportService(db).tool_jobs(limit=limit, offset=offset, status=status)


@router.get("/api/admin/dead-letters")
def admin_dead_letters(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    return ReportService(db).dead_letters(limit=limit, offset=offset)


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
def admin_agent_traces(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    riskLevel: str | None = Query(None),
    intent: str | None = Query(None),
):
    return ReportService(db).agent_run_traces(limit=limit, offset=offset, risk_level=riskLevel, intent=intent)


@router.get("/api/admin/tool-audits")
def admin_tool_audits(
    _: Annotated[UserAccount, Depends(require_admin)],
    db: Annotated[Session, Depends(get_db)],
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
):
    return ReportService(db).tool_audits(limit=limit, offset=offset, status=status)


@router.get("/api/admin/conversations/{session_id}")
def admin_conversation(session_id: str, _: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    try:
        return ReportService(db).conversation(session_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


def _builtin_knowledge_names_lower() -> set[str]:
    root = Path(__file__).resolve().parents[1] / "knowledge"
    if not root.is_dir():
        return set()
    return {p.name.lower() for p in root.iterdir() if p.is_file()}


def _validate_source(source: str):
    if (not source.strip() or source != source.strip() or len(source) > 240
            or any(c in source for c in "/\\:") or any(ord(c) < 32 for c in source)
            or source in {".", ".."}):
        raise HTTPException(422, "无效知识来源")
    if source.lower() in _builtin_knowledge_names_lower():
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
    except VectorStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return KnowledgeIngestResponse(source=request.source, chunks=chunks)


@router.get("/api/admin/knowledge/status")
def knowledge_status(_: Annotated[UserAccount, Depends(require_admin)], db: Annotated[Session, Depends(get_db)]):
    try:
        return KnowledgeService(db, get_settings()).status()
    except VectorStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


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
    except VectorStoreUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return KnowledgeIngestResponse(source=file.filename or "uploaded-file", chunks=chunks)
