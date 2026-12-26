from __future__ import annotations

from sqlalchemy.orm import Session

from app.models.entities import AlertRecord, AgentRunTrace, CaseNote, ChatMessage, ChatSession, DeadLetterRecord, ExcelRecord, PsychologicalReport, RiskCase, ToolAuditRecord, ToolJob, UserAccount
from app.schemas.dtos import AgentRunTraceResponse, CaseNoteResponse, ConversationMessageResponse, ConversationResponse, DeadLetterResponse, ReportResponse, RiskCaseResponse, ToolAuditResponse, ToolJobResponse, ToolRecordResponse


class ReportService:
    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def _clamp_window(limit: int, offset: int) -> tuple[int, int]:
        return max(1, min(int(limit), 500)), max(0, int(offset))

    def latest_reports(
        self,
        user_id: int | None = None,
        *,
        limit: int = 100,
        offset: int = 0,
        risk_level: str | None = None,
        intent: str | None = None,
    ) -> list[ReportResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(PsychologicalReport).order_by(PsychologicalReport.created_at.desc(), PsychologicalReport.id.desc())
        if user_id is not None:
            query = query.filter(PsychologicalReport.user_id == user_id)
        if risk_level:
            query = query.filter(PsychologicalReport.risk_level == risk_level.strip().upper())
        if intent:
            query = query.filter(PsychologicalReport.intent == intent.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        users, sessions = self._preload_users_and_sessions(rows)
        return [self._report_response(item, users.get(item.user_id), sessions.get(item.session_id)) for item in rows]

    def excel_records(self, *, limit: int = 100, offset: int = 0, status: str | None = None) -> list[ToolRecordResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(ExcelRecord).order_by(ExcelRecord.created_at.desc(), ExcelRecord.id.desc())
        if status:
            query = query.filter(ExcelRecord.status == status.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        return [
            ToolRecordResponse(id=row.id, reportId=row.report_id, status=row.status, message=row.message, createdAt=row.created_at, filePath=row.file_path)
            for row in rows
        ]

    def alert_records(self, *, limit: int = 100, offset: int = 0, status: str | None = None) -> list[ToolRecordResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(AlertRecord).order_by(AlertRecord.created_at.desc(), AlertRecord.id.desc())
        if status:
            query = query.filter(AlertRecord.status == status.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        return [
            ToolRecordResponse(
                id=row.id,
                reportId=row.report_id,
                status=row.status,
                message=row.message,
                createdAt=row.created_at,
                channel=row.channel,
                recipient=row.recipient,
            )
            for row in rows
        ]

    def risk_cases(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        risk_level: str | None = None,
        status: str | None = None,
    ) -> list[RiskCaseResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(RiskCase).order_by(RiskCase.updated_at.desc(), RiskCase.id.desc())
        if risk_level:
            query = query.filter(RiskCase.risk_level == risk_level.strip().upper())
        if status:
            query = query.filter(RiskCase.status == status.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        return [
            RiskCaseResponse(
                id=row.id,
                reportId=row.report_id,
                riskLevel=row.risk_level,
                status=row.status,
                owner=row.owner,
                summary=row.summary,
                handoffSummary=row.handoff_summary,
                acknowledgedBy=row.acknowledged_by,
                acknowledgedAt=row.acknowledged_at,
                createdAt=row.created_at,
                updatedAt=row.updated_at,
            )
            for row in rows
        ]

    def case_notes(self, case_id: int) -> list[CaseNoteResponse]:
        rows = self.db.query(CaseNote).filter(CaseNote.case_id == case_id).order_by(CaseNote.created_at.asc()).all()
        return [
            CaseNoteResponse(id=row.id, caseId=row.case_id, actor=row.actor, note=row.note, createdAt=row.created_at)
            for row in rows
        ]

    def tool_jobs(self, *, limit: int = 100, offset: int = 0, status: str | None = None) -> list[ToolJobResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(ToolJob).order_by(ToolJob.created_at.desc(), ToolJob.id.desc())
        if status:
            query = query.filter(ToolJob.status == status.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        return [
            ToolJobResponse(
                id=row.id,
                reportId=row.report_id,
                kind=row.kind,
                status=row.status,
                attempts=row.attempts,
                maxAttempts=row.max_attempts,
                dependsOnJobId=row.depends_on_job_id,
                runAfter=row.run_after,
                lastError=row.last_error,
                createdAt=row.created_at,
                updatedAt=row.updated_at,
            )
            for row in rows
        ]

    def dead_letters(self, *, limit: int = 100, offset: int = 0) -> list[DeadLetterResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        rows = (
            self.db.query(DeadLetterRecord)
            .order_by(DeadLetterRecord.created_at.desc(), DeadLetterRecord.id.desc())
            .offset(safe_offset)
            .limit(safe_limit)
            .all()
        )
        return [
            DeadLetterResponse(
                id=row.id,
                jobId=row.job_id,
                reportId=row.report_id,
                kind=row.kind,
                reason=row.reason,
                payload=row.payload,
                createdAt=row.created_at,
            )
            for row in rows
        ]

    def agent_run_traces(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        risk_level: str | None = None,
        intent: str | None = None,
    ) -> list[AgentRunTraceResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(AgentRunTrace).order_by(AgentRunTrace.created_at.desc(), AgentRunTrace.id.desc())
        if risk_level:
            query = query.filter(AgentRunTrace.risk_level == risk_level.strip().upper())
        if intent:
            query = query.filter(AgentRunTrace.intent == intent.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        users, sessions = self._preload_users_and_sessions(rows)
        responses = []
        for row in rows:
            user = users.get(row.user_id)
            session = sessions.get(row.session_id)
            responses.append(
                AgentRunTraceResponse(
                    id=row.id,
                    sessionId=session.public_id if session else "",
                    reportId=row.report_id,
                    username=user.username if user else "",
                    intent=row.intent,
                    riskLevel=row.risk_level,
                    originalInput=row.original_input,
                    sanitizedInput=row.sanitized_input,
                    memoryBrief=row.memory_brief,
                    agentSteps=_loads(row.agent_steps_json, []),
                    retrievedKnowledge=_loads(row.retrieved_knowledge_json, []),
                    responseMessages=_loads(row.response_messages_json, []),
                    assessment=_loads(row.assessment_json, {}),
                    createdAt=row.created_at,
                )
            )
        return responses

    def tool_audits(self, *, limit: int = 100, offset: int = 0, status: str | None = None) -> list[ToolAuditResponse]:
        safe_limit, safe_offset = self._clamp_window(limit, offset)
        query = self.db.query(ToolAuditRecord).order_by(ToolAuditRecord.created_at.desc(), ToolAuditRecord.id.desc())
        if status:
            query = query.filter(ToolAuditRecord.status == status.strip().upper())
        rows = query.offset(safe_offset).limit(safe_limit).all()
        return [
            ToolAuditResponse(
                id=row.id,
                jobId=row.job_id,
                reportId=row.report_id,
                toolName=row.tool_name,
                policy=row.policy,
                allowed=row.allowed,
                status=row.status,
                reason=row.reason,
                payload=_loads(row.payload, {}),
                createdAt=row.created_at,
                updatedAt=row.updated_at,
            )
            for row in rows
        ]

    def conversation(self, public_id: str) -> ConversationResponse:
        session = self.db.query(ChatSession).filter(ChatSession.public_id == public_id).first()
        if session is None:
            raise ValueError("Session not found")
        rows = self.db.query(ChatMessage).filter(ChatMessage.session_id == session.id).order_by(ChatMessage.created_at.asc()).all()
        return ConversationResponse(
            sessionId=session.public_id,
            title=session.title,
            messages=[ConversationMessageResponse(role=row.role, content=row.content, createdAt=row.created_at) for row in rows],
        )

    def _preload_users_and_sessions(self, rows) -> tuple[dict[int, UserAccount], dict[int, ChatSession]]:
        if not rows:
            return {}, {}
        user_ids = {row.user_id for row in rows if row.user_id is not None}
        session_ids = {row.session_id for row in rows if row.session_id is not None}
        users = (
            {u.id: u for u in self.db.query(UserAccount).filter(UserAccount.id.in_(user_ids)).all()}
            if user_ids
            else {}
        )
        sessions = (
            {s.id: s for s in self.db.query(ChatSession).filter(ChatSession.id.in_(session_ids)).all()}
            if session_ids
            else {}
        )
        return users, sessions

    def _report_response(
        self,
        report: PsychologicalReport,
        user: UserAccount | None = None,
        session: ChatSession | None = None,
    ) -> ReportResponse:
        if user is None and report.user_id is not None:
            user = self.db.get(UserAccount, report.user_id)
        if session is None and report.session_id is not None:
            session = self.db.get(ChatSession, report.session_id)
        return ReportResponse(
            id=report.id,
            sessionId=session.public_id if session else "",
            username=user.username if user else "",
            displayName=user.display_name if user else "",
            content=report.content,
            intent=report.intent,
            emotion=report.emotion,
            emotionScore=report.emotion_score,
            riskLevel=report.risk_level,
            confidence=report.confidence,
            summary=report.summary,
            createdAt=report.created_at,
        )


def _loads(raw: str, default):
    import json

    try:
        return json.loads(raw or "")
    except Exception:
        return default
