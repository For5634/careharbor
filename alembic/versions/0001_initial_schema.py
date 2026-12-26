"""Initial CareHarbor schema across all 14 operational tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-26 14:40:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_MEDIUMTEXT = sa.Text().with_variant(mysql.MEDIUMTEXT(), "mysql")


def upgrade() -> None:
    op.create_table(
        "user_accounts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False),
        sa.Column("password_hash", sa.String(length=128), nullable=False),
        sa.Column("roles_csv", sa.String(length=256), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_user_accounts_username", "user_accounts", ["username"], unique=True)

    op.create_table(
        "chat_sessions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("public_id", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=160), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["user_accounts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_sessions_public_id", "chat_sessions", ["public_id"], unique=True)

    op.create_table(
        "chat_turns",
        sa.Column("request_key", sa.String(length=110), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"]),
        sa.PrimaryKeyConstraint("request_key"),
    )
    op.create_index("ix_chat_turns_session_id", "chat_turns", ["session_id"], unique=False)

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["user_accounts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=256), nullable=False),
        sa.Column("source_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_knowledge_chunks_source", "knowledge_chunks", ["source"], unique=False)

    op.create_table(
        "psychological_reports",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=32), nullable=False),
        sa.Column("emotion", sa.String(length=32), nullable=False),
        sa.Column("emotion_score", sa.Float(), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["user_accounts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "risk_cases",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("owner", sa.String(length=128), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("handoff_summary", sa.Text(), nullable=False),
        sa.Column("acknowledged_by", sa.String(length=128), nullable=True),
        sa.Column("acknowledged_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_risk_cases_report_id", "risk_cases", ["report_id"], unique=True)
    op.create_index("ix_risk_cases_risk_level", "risk_cases", ["risk_level"], unique=False)
    op.create_index("ix_risk_cases_status", "risk_cases", ["status"], unique=False)

    op.create_table(
        "case_notes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("case_id", sa.Integer(), nullable=False),
        sa.Column("actor", sa.String(length=128), nullable=False),
        sa.Column("note", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_case_notes_case_id", "case_notes", ["case_id"], unique=False)

    op.create_table(
        "alert_records",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=False),
        sa.Column("channel", sa.String(length=64), nullable=False),
        sa.Column("recipient", sa.String(length=256), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_alert_records_report_id", "alert_records", ["report_id"], unique=False)

    op.create_table(
        "excel_records",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=False),
        sa.Column("file_path", sa.String(length=512), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_excel_records_report_id", "excel_records", ["report_id"], unique=False)

    op.create_table(
        "tool_jobs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("depends_on_job_id", sa.Integer(), nullable=True),
        sa.Column("run_after", sa.DateTime(), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_tool_jobs_depends_on_job_id", "tool_jobs", ["depends_on_job_id"], unique=False)
    op.create_index("ix_tool_jobs_kind", "tool_jobs", ["kind"], unique=False)
    op.create_index("ix_tool_jobs_report_id", "tool_jobs", ["report_id"], unique=False)
    op.create_index("ix_tool_jobs_run_after", "tool_jobs", ["run_after"], unique=False)
    op.create_index("ix_tool_jobs_status", "tool_jobs", ["status"], unique=False)

    op.create_table(
        "dead_letter_records",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=True),
        sa.Column("report_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("payload", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_dead_letter_records_job_id", "dead_letter_records", ["job_id"], unique=False)
    op.create_index("ix_dead_letter_records_kind", "dead_letter_records", ["kind"], unique=False)
    op.create_index("ix_dead_letter_records_report_id", "dead_letter_records", ["report_id"], unique=False)

    op.create_table(
        "agent_run_traces",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("report_id", sa.Integer(), nullable=True),
        sa.Column("intent", sa.String(length=32), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("original_input", sa.Text(), nullable=False),
        sa.Column("sanitized_input", sa.Text(), nullable=False),
        sa.Column("memory_brief", sa.Text(), nullable=False),
        sa.Column("agent_steps_json", _MEDIUMTEXT, nullable=False),
        sa.Column("retrieved_knowledge_json", _MEDIUMTEXT, nullable=False),
        sa.Column("response_messages_json", _MEDIUMTEXT, nullable=False),
        sa.Column("assessment_json", _MEDIUMTEXT, nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["user_accounts.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_agent_run_traces_intent", "agent_run_traces", ["intent"], unique=False)
    op.create_index("ix_agent_run_traces_report_id", "agent_run_traces", ["report_id"], unique=False)
    op.create_index("ix_agent_run_traces_risk_level", "agent_run_traces", ["risk_level"], unique=False)
    op.create_index("ix_agent_run_traces_session_id", "agent_run_traces", ["session_id"], unique=False)
    op.create_index("ix_agent_run_traces_user_id", "agent_run_traces", ["user_id"], unique=False)

    op.create_table(
        "tool_audit_records",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=True),
        sa.Column("report_id", sa.Integer(), nullable=True),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("policy", sa.String(length=128), nullable=False),
        sa.Column("allowed", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("payload", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_tool_audit_records_job_id", "tool_audit_records", ["job_id"], unique=False)
    op.create_index("ix_tool_audit_records_report_id", "tool_audit_records", ["report_id"], unique=False)
    op.create_index("ix_tool_audit_records_status", "tool_audit_records", ["status"], unique=False)
    op.create_index("ix_tool_audit_records_tool_name", "tool_audit_records", ["tool_name"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_tool_audit_records_tool_name", table_name="tool_audit_records")
    op.drop_index("ix_tool_audit_records_status", table_name="tool_audit_records")
    op.drop_index("ix_tool_audit_records_report_id", table_name="tool_audit_records")
    op.drop_index("ix_tool_audit_records_job_id", table_name="tool_audit_records")
    op.drop_table("tool_audit_records")

    op.drop_index("ix_agent_run_traces_user_id", table_name="agent_run_traces")
    op.drop_index("ix_agent_run_traces_session_id", table_name="agent_run_traces")
    op.drop_index("ix_agent_run_traces_risk_level", table_name="agent_run_traces")
    op.drop_index("ix_agent_run_traces_report_id", table_name="agent_run_traces")
    op.drop_index("ix_agent_run_traces_intent", table_name="agent_run_traces")
    op.drop_table("agent_run_traces")

    op.drop_index("ix_dead_letter_records_report_id", table_name="dead_letter_records")
    op.drop_index("ix_dead_letter_records_kind", table_name="dead_letter_records")
    op.drop_index("ix_dead_letter_records_job_id", table_name="dead_letter_records")
    op.drop_table("dead_letter_records")

    op.drop_index("ix_tool_jobs_status", table_name="tool_jobs")
    op.drop_index("ix_tool_jobs_run_after", table_name="tool_jobs")
    op.drop_index("ix_tool_jobs_report_id", table_name="tool_jobs")
    op.drop_index("ix_tool_jobs_kind", table_name="tool_jobs")
    op.drop_index("ix_tool_jobs_depends_on_job_id", table_name="tool_jobs")
    op.drop_table("tool_jobs")

    op.drop_index("ix_excel_records_report_id", table_name="excel_records")
    op.drop_table("excel_records")

    op.drop_index("ix_alert_records_report_id", table_name="alert_records")
    op.drop_table("alert_records")

    op.drop_index("ix_case_notes_case_id", table_name="case_notes")
    op.drop_table("case_notes")

    op.drop_index("ix_risk_cases_status", table_name="risk_cases")
    op.drop_index("ix_risk_cases_risk_level", table_name="risk_cases")
    op.drop_index("ix_risk_cases_report_id", table_name="risk_cases")
    op.drop_table("risk_cases")

    op.drop_table("psychological_reports")

    op.drop_index("ix_knowledge_chunks_source", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")

    op.drop_table("chat_messages")

    op.drop_index("ix_chat_turns_session_id", table_name="chat_turns")
    op.drop_table("chat_turns")

    op.drop_index("ix_chat_sessions_public_id", table_name="chat_sessions")
    op.drop_table("chat_sessions")

    op.drop_index("ix_user_accounts_username", table_name="user_accounts")
    op.drop_table("user_accounts")
