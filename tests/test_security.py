import base64
import hashlib
import unittest

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from starlette.requests import Request

from app.core.bootstrap import (
    _validate_bootstrap_credentials,
    _validate_production_accounts,
    _validate_runtime_security,
)
from app.core.config import Settings
from app.core.database import Base
from app.core.security import (
    _user_from_access_token,
    create_access_token,
    current_user,
    hash_password,
    password_needs_rehash,
    verify_password,
)
from app.models.entities import UserAccount


class PasswordSecurityTests(unittest.TestCase):
    def test_scrypt_hashes_are_salted_and_verifiable(self):
        first = hash_password("correct horse battery staple")
        second = hash_password("correct horse battery staple")

        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("scrypt$"))
        self.assertLessEqual(len(first), 128)
        self.assertTrue(verify_password("correct horse battery staple", first))
        self.assertFalse(verify_password("wrong", first))
        self.assertFalse(password_needs_rehash(first))

    def test_legacy_sha256_is_verified_then_upgraded_on_login(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        try:
            legacy = hashlib.sha256(b"legacy-password").hexdigest()
            user = UserAccount(username="legacy", display_name="Legacy", password_hash=legacy)
            db.add(user)
            db.commit()
            token = base64.b64encode(b"legacy:legacy-password").decode("ascii")
            request = Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": "/api/profile",
                    "headers": [(b"authorization", f"Basic {token}".encode("ascii"))],
                }
            )

            authenticated = current_user(request, db)

            self.assertEqual(authenticated.username, "legacy")
            self.assertTrue(authenticated.password_hash.startswith("scrypt$"))
            self.assertTrue(verify_password("legacy-password", authenticated.password_hash))
        finally:
            db.close()
            engine.dispose()

    def test_bad_password_is_rejected(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        try:
            db.add(UserAccount(username="student", display_name="Student", password_hash=hash_password("right")))
            db.commit()
            token = base64.b64encode(b"student:wrong").decode("ascii")
            request = Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": "/api/profile",
                    "headers": [(b"authorization", f"Basic {token}".encode("ascii"))],
                }
            )

            with self.assertRaises(HTTPException) as caught:
                current_user(request, db)
            self.assertEqual(caught.exception.status_code, 401)
        finally:
            db.close()
            engine.dispose()

    def test_production_rejects_default_bootstrap_passwords(self):
        insecure = Settings(_env_file=None, app_environment="production")
        with self.assertRaises(RuntimeError):
            _validate_bootstrap_credentials(insecure)

        secure = Settings(
            _env_file=None,
            app_environment="production",
            bootstrap_admin_password="unique-admin-password",
            bootstrap_student_password="unique-student-password",
        )
        _validate_bootstrap_credentials(secure)

    def test_production_rejects_existing_default_accounts(self):
        settings = Settings(_env_file=None, app_environment="production")
        users = [
            UserAccount(
                username="admin",
                display_name="Admin",
                password_hash=hash_password("admin123"),
            )
        ]
        with self.assertRaises(RuntimeError):
            _validate_production_accounts(users, settings)

    def test_bearer_token_is_signed_and_tamper_evident(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        settings = Settings(
            _env_file=None,
            auth_token_secret="a-production-shaped-secret-value-123",
            auth_allow_basic=False,
        )
        try:
            user = UserAccount(username="token-user", display_name="Token User", password_hash=hash_password("pw"))
            db.add(user)
            db.commit()
            token = create_access_token(user, settings)

            self.assertEqual(_user_from_access_token(token, db, settings).id, user.id)
            with self.assertRaises(HTTPException):
                _user_from_access_token(token[:-1] + ("A" if token[-1] != "A" else "B"), db, settings)
        finally:
            db.close()
            engine.dispose()

    def test_production_requires_bearer_only_and_independent_secret(self):
        with self.assertRaises(RuntimeError):
            _validate_runtime_security(Settings(_env_file=None, app_environment="production"))

        secure = Settings(
            _env_file=None,
            app_environment="production",
            auth_allow_basic=False,
            auth_token_secret="an-independent-production-secret-value",
        )
        _validate_runtime_security(secure)


if __name__ == "__main__":
    unittest.main()
