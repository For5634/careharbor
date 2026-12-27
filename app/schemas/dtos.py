from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Optional

from pydantic import BaseModel, Field, PlainSerializer


def _serialize_utc(value: datetime) -> str:
    aware = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return aware.isoformat().replace("+00:00", "Z")


UtcDatetime = Annotated[datetime, PlainSerializer(_serialize_utc, return_type=str, when_used="json")]


class ChatRequest(BaseModel):
    requestId: str | None = Field(None, pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    message: str = Field(min_length=1, max_length=8000, pattern=r"\S")
    sessionId: Optional[str] = None


class AuthLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class PasswordChangeRequest(BaseModel):
    currentPassword: str = Field(min_length=1, max_length=1024)
    newPassword: str = Field(min_length=8, max_length=1024)


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    displayName: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=8, max_length=1024)
    role: str = Field(default="student", pattern=r"^(student|admin)$")


class UserAccountResponse(BaseModel):
    id: int
    username: str
    displayName: str
    roles: list[str]
    createdAt: UtcDatetime


class ChatStreamEvent(BaseModel):
    sessionId: Optional[str] = None
    content: Optional[str] = None
    message: Optional[str] = None
    type: str


class KnowledgeIngestRequest(BaseModel):
    source: str = Field(min_length=1, max_length=240)
    content: str = Field(min_length=1, max_length=500_000)


class KnowledgeIngestResponse(BaseModel):
    source: str
    chunks: int


class StudentReportResponse(BaseModel):
    sessionId: str
    createdAt: UtcDatetime


class StudentSessionSummaryResponse(BaseModel):
    sessionId: str
    title: str
    messageCount: int
    createdAt: UtcDatetime
    updatedAt: UtcDatetime


class ReportResponse(BaseModel):
    id: int
    sessionId: str
    username: str
    displayName: str
    content: str
    intent: str
    emotion: str
    emotionScore: float
    riskLevel: str
    confidence: float
    summary: str
    createdAt: UtcDatetime


class ConversationMessageResponse(BaseModel):
    role: str
    content: str
    createdAt: UtcDatetime


class ConversationResponse(BaseModel):
    sessionId: str
    title: str
    messages: list[ConversationMessageResponse]


class ToolRecordResponse(BaseModel):
    id: int
    reportId: int
    status: str
    message: str
    createdAt: UtcDatetime
    channel: Optional[str] = None
    recipient: Optional[str] = None
    filePath: Optional[str] = None


class RiskCaseResponse(BaseModel):
    id: int
    reportId: int
    riskLevel: str
    status: str
    owner: str
    summary: str
    handoffSummary: str
    acknowledgedBy: Optional[str] = None
    acknowledgedAt: Optional[UtcDatetime] = None
    createdAt: UtcDatetime
    updatedAt: UtcDatetime


class CaseNoteResponse(BaseModel):
    id: int
    caseId: int
    actor: str
    note: str
    createdAt: UtcDatetime


class CaseAckRequest(BaseModel):
    note: str = Field(default="", max_length=2000)


class CaseNoteCreateRequest(BaseModel):
    note: str = Field(min_length=1, max_length=2000)


class ToolJobResponse(BaseModel):
    id: int
    reportId: int
    kind: str
    status: str
    attempts: int
    maxAttempts: int
    dependsOnJobId: Optional[int] = None
    runAfter: UtcDatetime
    lastError: str
    createdAt: UtcDatetime
    updatedAt: UtcDatetime


class DeadLetterResponse(BaseModel):
    id: int
    jobId: Optional[int] = None
    reportId: int
    kind: str
    reason: str
    payload: str
    createdAt: UtcDatetime


class AgentRunTraceResponse(BaseModel):
    id: int
    sessionId: str
    reportId: Optional[int] = None
    username: str
    intent: str
    riskLevel: str
    originalInput: str
    sanitizedInput: str
    memoryBrief: str
    agentSteps: list[dict[str, Any]]
    retrievedKnowledge: list[dict[str, Any]]
    responseMessages: list[dict[str, Any]]
    assessment: dict[str, Any]
    createdAt: UtcDatetime


class ToolAuditResponse(BaseModel):
    id: int
    jobId: Optional[int] = None
    reportId: Optional[int] = None
    toolName: str
    policy: str
    allowed: bool
    status: str
    reason: str
    payload: dict[str, Any]
    createdAt: UtcDatetime
    updatedAt: UtcDatetime


class AiMessage(BaseModel):
    role: str
    content: str


def authority(role: str) -> dict[str, Any]:
    return {"authority": role}
