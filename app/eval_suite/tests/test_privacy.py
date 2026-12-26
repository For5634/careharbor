from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.api.routes import my_reports, agent_status
from app.core.security import create_access_token, _user_from_access_token
from app.core.config import Settings


def test_student_fields():
    student = SimpleNamespace(id=1, roles=["ROLE_USER"])
    report = SimpleNamespace(sessionId="s", createdAt=datetime.now(), riskLevel="HIGH", summary="internal")
    with patch("app.api.routes.ReportService.latest_reports", return_value=[report]):
        assert set(my_reports(student, None)[0].model_dump()) == {"sessionId", "createdAt"}
    assert "skills" not in agent_status(student)


def test_expiry_and_credential_change():
    settings = Settings(_env_file=None, auth_token_ttl_seconds=60)
    user = SimpleNamespace(id=1, username="sample", password_hash="old")
    db = SimpleNamespace(get=lambda *args: user)
    with patch("app.core.security.time.time", return_value=100):
        token = create_access_token(user, settings)
    with patch("app.core.security.time.time", return_value=160), pytest.raises(HTTPException):
        _user_from_access_token(token, db, settings)
    user.password_hash = "new"
    with patch("app.core.security.time.time", return_value=110), pytest.raises(HTTPException):
        _user_from_access_token(token, db, settings)
