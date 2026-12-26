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

            # Verify downgrade removes every domain table cleanly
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
                migrated_again = set(inspect(engine3).get_table_names()) - {"alembic_version"}
                self.assertEqual(migrated_again, set(Base.metadata.tables.keys()))
            finally:
                engine3.dispose()


if __name__ == "__main__":
    unittest.main()
