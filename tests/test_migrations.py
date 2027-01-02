from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import AgentRunTrace, ChatSession, UserAccount

ROOT = Path(__file__).resolve().parents[1]


def _alembic_config(db_url: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


class AlembicMigrationTests(unittest.TestCase):
    def test_upgrade_matches_orm_metadata_with_zero_drift_and_clean_downgrade(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_url = f"sqlite:///{Path(tmpdir) / 'migrations.sqlite3'}"
            cfg = _alembic_config(db_url)

            command.upgrade(cfg, "head")

            engine = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                inspector = inspect(engine)
                migrated_tables = set(inspector.get_table_names()) - {"alembic_version"}
                expected_tables = set(Base.metadata.tables.keys())
                self.assertEqual(migrated_tables, expected_tables)

                expected_composite_indexes = {
                    "chat_sessions": {"ix_chat_sessions_user_updated"},
                    "chat_messages": {"ix_chat_messages_session_id_id"},
                    "psychological_reports": {"ix_psych_reports_risk_created", "ix_psych_reports_user_created"},
                    "risk_cases": {"ix_risk_cases_status_updated"},
                    "tool_jobs": {"ix_tool_jobs_status_run_after", "ix_tool_jobs_report_kind_status"},
                    "agent_run_traces": {"ix_agent_traces_risk_created", "ix_agent_traces_intent_risk_created"},
                }
                for table_name, expected_names in expected_composite_indexes.items():
                    present = {idx["name"] for idx in inspector.get_indexes(table_name)}
                    self.assertTrue(
                        expected_names.issubset(present),
                        f"Missing composite indexes on {table_name}: {expected_names - present}",
                    )

                with engine.connect() as conn:
                    mc = MigrationContext.configure(
                        conn,
                        opts={"compare_type": True, "compare_server_default": True},
                    )
                    diffs = compare_metadata(mc, Base.metadata)
                    self.assertEqual(diffs, [], f"Schema drift detected between Alembic and ORM models: {diffs}")

                # Verify basic ORM persistence works on the migrated schema
                with Session(engine) as db:
                    user = UserAccount(
                        username="mig_student",
                        display_name="Migration Student",
                        password_hash="unused",
                        roles_csv="ROLE_USER",
                    )
                    db.add(user)
                    db.flush()
                    sess = ChatSession(user_id=user.id, public_id="mig-session-1", title="Migration")
                    db.add(sess)
                    db.flush()
                    trace = AgentRunTrace(
                        user_id=user.id,
                        session_id=sess.id,
                        intent="CHAT",
                        risk_level="LOW",
                        original_input="hello",
                        sanitized_input="hello",
                        agent_steps_json="[]",
                    )
                    db.add(trace)
                    db.commit()
                    self.assertIsNotNone(trace.id)
            finally:
                engine.dispose()

            # Verify incremental downgrade to 0001 removes 0002 indexes while keeping tables intact
            command.downgrade(cfg, "0001_initial_schema")
            engine_mid = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                mid_insp = inspect(engine_mid)
                self.assertEqual(set(mid_insp.get_table_names()) - {"alembic_version"}, set(Base.metadata.tables.keys()))
                self.assertNotIn(
                    "ix_tool_jobs_status_run_after",
                    {idx["name"] for idx in mid_insp.get_indexes("tool_jobs")},
                )
            finally:
                engine_mid.dispose()

            # Verify full downgrade removes every domain table cleanly
            command.downgrade(cfg, "base")
            engine2 = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                remaining = set(inspect(engine2).get_table_names()) - {"alembic_version"}
                self.assertEqual(remaining, set())
            finally:
                engine2.dispose()

            # Verify re-upgrade from base back to head works cleanly
            command.upgrade(cfg, "head")
            engine3 = create_engine(db_url, connect_args={"check_same_thread": False})
            try:
                insp3 = inspect(engine3)
                migrated_again = set(insp3.get_table_names()) - {"alembic_version"}
                self.assertEqual(migrated_again, set(Base.metadata.tables.keys()))
                self.assertIn(
                    "ix_agent_traces_intent_risk_created",
                    {idx["name"] for idx in insp3.get_indexes("agent_run_traces")},
                )
            finally:
                engine3.dispose()


if __name__ == "__main__":
    unittest.main()
