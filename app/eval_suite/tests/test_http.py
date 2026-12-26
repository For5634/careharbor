from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import router
from app.core.database import Base, get_db
from app.core.security import create_access_token
from app.core.config import Settings
from app.models.entities import ChatSession, PsychologicalReport, UserAccount
from app.main import KnowledgeBodyLimit
from app.services.memory import RedisShortTermMemoryStore


def test_http_student_isolation():
    app = FastAPI()
    app.add_middleware(KnowledgeBodyLimit)
    app.include_router(router)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    settings = Settings(_env_file=None, ai_provider="mock", knowledge_vector_enabled=False,
                        tool_queue_enabled=True, agent_framework="custom")

    def override():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override
    with factory() as db:
        headers = []
        for i, roles in enumerate(["ROLE_USER", "ROLE_USER", "", "ROLE_ADMIN"]):
            user = UserAccount(username=f"test{i}", password_hash="unused", roles_csv=roles, display_name="Test")
            db.add(user)
            db.flush()
            headers.append({"Authorization": "Bearer " + create_access_token(user, settings)})
            session = ChatSession(user_id=user.id, title="example", public_id=f"session-{i}")
            db.add(session)
            db.flush()
            db.add(PsychologicalReport(user_id=user.id, session_id=session.id, summary="internal",
                                       content="private", intent="RISK", emotion="HIGH_RISK",
                                       emotion_score=4, confidence=.95, risk_level="HIGH"))
        db.commit()
    with (patch("app.api.routes.get_settings", return_value=settings),
          patch("app.core.security.get_settings", return_value=settings),
          patch.object(RedisShortTermMemoryStore, "_connect", return_value=None),
          TestClient(app) as client):
        for path in ("/api/admin/reports", "/api/admin/agent-traces", "/api/admin/cases"):
            assert client.get(path, headers=headers[0]).status_code == 403
        mine = client.get("/api/reports/me", headers=headers[0]).json()
        assert len(mine) == 1 and mine[0]["sessionId"] == "session-0"
        assert set(mine[0]) == {"sessionId", "createdAt"}
        for h in headers[2:]:
            assert client.post("/api/chat/stream", headers=h, json={"message": "hello"}).status_code == 403
        cross = client.post("/api/chat/stream", headers=headers[0],
                            json={"message": "hello", "sessionId": "session-1"})
        assert "event: error" in cross.text and "Session not found" not in cross.text
        assert client.post("/api/admin/knowledge", headers=headers[-1],
                           json={"source": "note", "content": "A"*6_291_456}).status_code == 413
    engine.dispose()
