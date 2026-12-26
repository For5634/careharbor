import base64
from collections import deque
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.config import Settings, get_settings
from app.models.entities import UserAccount


logger = logging.getLogger(__name__)
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 5
SCRYPT_DKLEN = 32
SCRYPT_MAXMEM = 64 * 1024 * 1024


class AuthRateLimiter:
    """Sliding-window limiter for failed password/Basic auth attempts."""

    def __init__(self, *, window_seconds: float = 60.0, max_per_account: int = 12, max_per_ip: int = 40):
        self.window_seconds = window_seconds
        self.max_per_account = max_per_account
        self.max_per_ip = max_per_ip
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check(self, client_ip: str, username: str) -> None:
        now = time.monotonic()
        ip_key = f"ip:{client_ip or 'unknown'}"
        acct_key = f"acct:{client_ip or 'unknown'}:{(username or '').strip().lower()}"
        with self._lock:
            for key, limit in ((acct_key, self.max_per_account), (ip_key, self.max_per_ip)):
                bucket = self._buckets.get(key)
                if not bucket:
                    continue
                self._prune(bucket, now)
                if not bucket:
                    self._buckets.pop(key, None)
                    continue
                if len(bucket) >= limit:
                    retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="认证失败次数过多，请稍后再试",
                        headers={"Retry-After": str(retry_after)},
                    )

    def record_failure(self, client_ip: str, username: str) -> None:
        now = time.monotonic()
        ip_key = f"ip:{client_ip or 'unknown'}"
        acct_key = f"acct:{client_ip or 'unknown'}:{(username or '').strip().lower()}"
        with self._lock:
            for key in (acct_key, ip_key):
                bucket = self._buckets.setdefault(key, deque())
                self._prune(bucket, now)
                bucket.append(now)
            if len(self._buckets) > 4096:
                for key in list(self._buckets.keys())[:1024]:
                    bucket = self._buckets.get(key)
                    if bucket is not None:
                        self._prune(bucket, now)
                        if not bucket:
                            self._buckets.pop(key, None)

    def record_success(self, client_ip: str, username: str) -> None:
        acct_key = f"acct:{client_ip or 'unknown'}:{(username or '').strip().lower()}"
        with self._lock:
            self._buckets.pop(acct_key, None)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_AUTH_RATE_LIMITER = AuthRateLimiter()


def reset_auth_rate_limiter() -> None:
    _AUTH_RATE_LIMITER.reset()


def client_ip_from_request(request: Request | None) -> str:
    if request is None:
        return ""
    client = getattr(request, "client", None)
    return str(getattr(client, "host", "") or "")


def hash_password(password: str) -> str:
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
        maxmem=SCRYPT_MAXMEM,
    )
    return "$".join(
        [
            "scrypt",
            str(SCRYPT_N),
            str(SCRYPT_R),
            str(SCRYPT_P),
            _encode(salt),
            _encode(digest),
        ]
    )


def verify_password(password: str, hashed: str) -> bool:
    if not password or not hashed:
        return False
    if hashed.startswith("scrypt$"):
        try:
            _, n, r, p, salt, expected = hashed.split("$", 5)
            digest = hashlib.scrypt(
                password.encode("utf-8"),
                salt=_decode(salt),
                n=int(n),
                r=int(r),
                p=int(p),
                dklen=len(_decode(expected)),
                maxmem=SCRYPT_MAXMEM,
            )
            return hmac.compare_digest(digest, _decode(expected))
        except (TypeError, ValueError):
            return False
    # Backward-compatible verification for legacy unsalted SHA-256 rows. A
    # successful login upgrades the row immediately in current_user().
    if re.fullmatch(r"[0-9a-f]{64}", hashed):
        legacy = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(legacy, hashed)
    return False


def password_needs_rehash(hashed: str) -> bool:
    if not hashed.startswith("scrypt$"):
        return True
    try:
        _, n, r, p, _, _ = hashed.split("$", 5)
        return (int(n), int(r), int(p)) != (SCRYPT_N, SCRYPT_R, SCRYPT_P)
    except (TypeError, ValueError):
        return True


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


_DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def _credentials(request: Request) -> tuple[str, str]:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("basic "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing Basic authorization")
    try:
        decoded = base64.b64decode(header.split(" ", 1)[1], validate=True).decode("utf-8")
        username, password = decoded.split(":", 1)
        if not username or not password or len(username) > 64 or len(password) > 1024:
            raise ValueError("invalid credential length")
        return username, password
    except Exception as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid Basic authorization") from exc


def current_user(request: Request, db: Annotated[Session, Depends(get_db)]) -> UserAccount:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return _user_from_access_token(header.split(" ", 1)[1], db, get_settings())
    if not get_settings().auth_allow_basic:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bearer authorization required")
    username, password = _credentials(request)
    return authenticate_credentials(username, password, db, client_ip=client_ip_from_request(request))


def authenticate_credentials(username: str, password: str, db: Session, *, client_ip: str = "") -> UserAccount:
    _AUTH_RATE_LIMITER.check(client_ip, username)
    row = db.query(UserAccount.id, UserAccount.password_hash).filter(UserAccount.username == username).first()
    user_id = row[0] if row is not None else None
    stored_hash = row[1] if row is not None else _DUMMY_PASSWORD_HASH
    # Release pooled DB connection back to QueuePool before running CPU/memory-intensive scrypt.
    if not db.new and not db.dirty and not db.deleted:
        db.rollback()
    verified = verify_password(password, stored_hash)
    if user_id is None or not verified:
        _AUTH_RATE_LIMITER.record_failure(client_ip, username)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bad credentials")
    _AUTH_RATE_LIMITER.record_success(client_ip, username)
    user = db.get(UserAccount, user_id)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bad credentials")
    if password_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        try:
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Failed to upgrade password hash for user_id=%s", user.id)
    return user


def _credential_version(user: UserAccount, settings: Settings) -> str:
    return hmac.new(settings.auth_token_secret.encode(), b"credential-v1:" + user.password_hash.encode(),
                    hashlib.sha256).hexdigest()


def create_access_token(user: UserAccount, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    now = int(time.time())
    payload = {
        "sub": int(user.id),
        "username": user.username,
        "iat": now,
        "cv": _credential_version(user, settings),
        "exp": now + max(60, int(settings.auth_token_ttl_seconds)),
        "nonce": secrets.token_urlsafe(12),
    }
    encoded = _encode(json.dumps(payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = hmac.new(settings.auth_token_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded}.{_encode(signature)}"


def _user_from_access_token(token: str, db: Session, settings: Settings) -> UserAccount:
    try:
        encoded, supplied_signature = token.split(".", 1)
        expected_signature = hmac.new(
            settings.auth_token_secret.encode("utf-8"),
            encoded.encode("ascii"),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(_encode(expected_signature), supplied_signature):
            raise ValueError("bad signature")
        payload = json.loads(_decode(encoded).decode("utf-8"))
        if not isinstance(payload, dict) or int(payload.get("exp", 0)) <= int(time.time()):
            raise ValueError("expired token")
        user_id = int(payload["sub"])
        username = str(payload["username"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired access token") from exc
    user = db.get(UserAccount, user_id)
    if (user is None or user.username != username
            or not hmac.compare_digest(_credential_version(user, settings), str(payload.get("cv", "")))):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired access token")
    return user


def require_admin(user: Annotated[UserAccount, Depends(current_user)]) -> UserAccount:
    if "ROLE_ADMIN" not in user.roles:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin role required")
    return user

