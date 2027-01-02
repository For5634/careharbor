"""Add composite indexes for hot operational queries.

Revision ID: 0002_add_hot_query_indexes
Revises: 0001_initial_schema
Create Date: 2027-01-02 15:30:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_add_hot_query_indexes"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index("ix_chat_sessions_user_updated", "chat_sessions", ["user_id", "updated_at"], unique=False)
    op.create_index("ix_chat_messages_session_id_id", "chat_messages", ["session_id", "id"], unique=False)
    op.create_index("ix_psych_reports_risk_created", "psychological_reports", ["risk_level", "created_at"], unique=False)
    op.create_index("ix_psych_reports_user_created", "psychological_reports", ["user_id", "created_at"], unique=False)
    op.create_index("ix_risk_cases_status_updated", "risk_cases", ["status", "updated_at"], unique=False)
    op.create_index("ix_tool_jobs_status_run_after", "tool_jobs", ["status", "run_after"], unique=False)
    op.create_index("ix_tool_jobs_report_kind_status", "tool_jobs", ["report_id", "kind", "status"], unique=False)
    op.create_index("ix_agent_traces_risk_created", "agent_run_traces", ["risk_level", "created_at"], unique=False)
    op.create_index(
        "ix_agent_traces_intent_risk_created",
        "agent_run_traces",
        ["intent", "risk_level", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_agent_traces_intent_risk_created", table_name="agent_run_traces")
    op.drop_index("ix_agent_traces_risk_created", table_name="agent_run_traces")
    op.drop_index("ix_tool_jobs_report_kind_status", table_name="tool_jobs")
    op.drop_index("ix_tool_jobs_status_run_after", table_name="tool_jobs")
    op.drop_index("ix_risk_cases_status_updated", table_name="risk_cases")
    op.drop_index("ix_psych_reports_user_created", table_name="psychological_reports")
    op.drop_index("ix_psych_reports_risk_created", table_name="psychological_reports")
    op.drop_index("ix_chat_messages_session_id_id", table_name="chat_messages")
    op.drop_index("ix_chat_sessions_user_updated", table_name="chat_sessions")
