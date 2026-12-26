from pathlib import Path

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import Base, engine
from app.core.security import hash_password, verify_password
from app.models.entities import UserAccount
from app.services.knowledge import KnowledgeService


def create_schema() -> None:
    Base.metadata.create_all(bind=engine)


def seed_data(db: Session) -> None:
    settings = get_settings()
    users = db.query(UserAccount).all()
    if settings.is_production:
        _validate_runtime_security(settings)
        if not settings.tool_queue_enabled:
            raise RuntimeError("Production requires the durable tool queue")
        if (settings.alert_email_delivery_mode.strip().lower() != "smtp"
                or not settings.smtp_host.strip() or not settings.alert_email_to.strip()
                or not (settings.alert_email_from.strip() or settings.smtp_username.strip())):
            raise RuntimeError("Production requires a configured SMTP alert channel")
        if not (settings.smtp_use_tls or settings.smtp_use_ssl):
            raise RuntimeError("Production SMTP requires TLS or SSL encryption")
        _validate_production_accounts(users, settings)
    if not users and settings.bootstrap_users_enabled:
        _validate_bootstrap_credentials(settings)
        admin = UserAccount(
            username=settings.bootstrap_admin_username,
            display_name="Counselor Admin",
            password_hash=hash_password(settings.bootstrap_admin_password),
        )
        admin.roles = {"ROLE_ADMIN", "ROLE_USER"}
        student = UserAccount(
            username=settings.bootstrap_student_username,
            display_name="Demo Student",
            password_hash=hash_password(settings.bootstrap_student_password),
        )
        student.roles = {"ROLE_USER"}
        db.add_all([admin, student])
        try:
            db.commit()
        except IntegrityError:
            # Another worker initialized the seed accounts concurrently.
            db.rollback()
    elif not users and settings.is_production:
        raise RuntimeError("Production database has no users and BOOTSTRAP_USERS_ENABLED=false")

    service = KnowledgeService(db, settings)
    root = Path(__file__).resolve().parents[1]
    for file in sorted((root / "knowledge").glob("*.md")):
        service.ensure_source(file.name, file.read_text(encoding="utf-8"))
    if settings.knowledge_confidence_enabled and service._load_confidence_calibration() is None:
        import logging
        logging.getLogger(__name__).error("Retrieval calibration unavailable. Recalibrate the current corpus before serving.")


def _validate_bootstrap_credentials(settings) -> None:
    if settings.bootstrap_admin_username == settings.bootstrap_student_username:
        raise RuntimeError("Bootstrap admin and student usernames must be different")
    if not settings.is_production:
        return
    passwords = [settings.bootstrap_admin_password, settings.bootstrap_student_password]
    if passwords[0] == passwords[1]:
        raise RuntimeError("Production bootstrap admin and student passwords must be different")
    if any(value in {"admin123", "student123"} or len(value) < 12 for value in passwords):
        raise RuntimeError("Production bootstrap passwords must be unique secrets with at least 12 characters")


def _validate_production_accounts(users: list[UserAccount], settings) -> None:
    for user in users:
        if verify_password("admin123", user.password_hash):
            raise RuntimeError("Refusing production startup with the default admin password")
        if verify_password("student123", user.password_hash):
            raise RuntimeError("Refusing production startup with the default student password")


def _validate_runtime_security(settings) -> None:
    if settings.auth_allow_basic:
        raise RuntimeError("Production requires AUTH_ALLOW_BASIC=false")
    secret = settings.auth_token_secret.strip()
    if secret == "development-only-secret-change-me" or len(secret) < 32:
        raise RuntimeError("Production AUTH_TOKEN_SECRET must be an independent secret with at least 32 characters")
