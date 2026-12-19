"""Auth layer: password hashing, JWT session tokens, login rate limiting.

Session state lives in a signed JWT held in an HttpOnly cookie (not
localStorage, to keep it out of reach of XSS). Logging out revokes the token's
"jti" in the database (``revoked_tokens``), so a logged-out token stays dead
across restarts and redeploys. There is no refresh-token rotation.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import Cookie, Depends, HTTPException, Request
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from db import get_db
from models import RevokedToken

load_dotenv(Path(__file__).resolve().parent / ".env")

JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_DAYS = 30
COOKIE_NAME = "yapper_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


# Logout revocation is stored in Postgres (``revoked_tokens``, keyed by the
# token's "jti" claim rather than the raw token). The in-memory dict below is
# only a fast path for tokens this process already knows are revoked; the
# database is the source of truth, so revocations survive restarts/redeploys.
_known_revoked: dict[str, float] = {}  # jti -> unix expiry
_revoked_lock = Lock()


def create_access_token(user_id: str) -> str:
    if not JWT_SECRET:
        raise RuntimeError("Missing JWT_SECRET.")
    expire = datetime.now(timezone.utc) + timedelta(days=JWT_EXPIRE_DAYS)
    payload = {"sub": user_id, "exp": expire, "jti": uuid.uuid4().hex}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _decode_payload(token: str) -> dict | None:
    """Verify signature + expiry. Does NOT check revocation."""
    if not JWT_SECRET:
        return None
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        return None


async def _is_revoked(jti: str | None, db: AsyncSession) -> bool:
    if not jti:
        # Tokens issued before revocation existed carry no jti and can't be
        # individually revoked; they simply age out (max 30 days).
        return False
    with _revoked_lock:
        if jti in _known_revoked:
            return True
    found = await db.scalar(select(RevokedToken.jti).where(RevokedToken.jti == jti))
    if found:
        with _revoked_lock:
            _known_revoked[jti] = time.time() + JWT_EXPIRE_DAYS * 24 * 3600
        return True
    return False


async def revoke_token(token: str, db: AsyncSession) -> None:
    """Persist a logout. Safe to call twice and with invalid/expired tokens."""
    payload = _decode_payload(token)
    if not payload:
        return
    jti = payload.get("jti")
    if not jti:
        return
    expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc).replace(tzinfo=None)

    await db.execute(
        pg_insert(RevokedToken)
        .values(jti=jti, expires_at=expires_at)
        .on_conflict_do_nothing(index_elements=["jti"])
    )
    # Housekeeping: a revoked token that has expired on its own no longer needs a row.
    await db.execute(
        delete(RevokedToken).where(RevokedToken.expires_at < datetime.now(timezone.utc).replace(tzinfo=None))
    )
    await db.commit()

    with _revoked_lock:
        now = time.time()
        for known_jti in [j for j, exp in _known_revoked.items() if exp < now]:
            del _known_revoked[known_jti]
        _known_revoked[jti] = float(payload["exp"])


async def get_current_user_id(
    session_token: str | None = Cookie(default=None, alias=COOKIE_NAME),
    db: AsyncSession = Depends(get_db),
) -> str:
    payload = _decode_payload(session_token) if session_token else None
    if not payload or not payload.get("sub") or await _is_revoked(payload.get("jti"), db):
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    return payload["sub"]


def set_session_cookie(response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=JWT_EXPIRE_DAYS * 24 * 3600,
        path="/",
    )


def clear_session_cookie(response) -> None:
    response.delete_cookie(COOKIE_NAME, path="/")


# --- Rate limiting: brute-force / mass-signup guard, not a precision limiter.
# In-memory and per-process -- fine at this scale (no Redis needed); resets
# on restart/redeploy, which just means attempt counts reset too.

LOGIN_WINDOW_SECONDS = 15 * 60
LOGIN_MAX_ATTEMPTS = 5

# Looser than login (real users rarely sign up more than once), but present --
# an unlimited signup endpoint lets one IP mint accounts to multiply its
# effective /chat quota past the per-user daily message cap.
SIGNUP_WINDOW_SECONDS = 60 * 60
SIGNUP_MAX_ATTEMPTS = 5

_attempts: dict[tuple[str, str], list[float]] = {}
_attempts_lock = Lock()


def _client_ip(request: Request) -> str:
    # Render's own community reports disagree on whether X-Forwarded-For is
    # trustworthy or client-spoofable on their platform (there's an open
    # Render feedback thread titled "Send the correct X-Forwarded-For" about
    # exactly this). Cloudflare -- which sits in front of Render's edge --
    # sets CF-Connecting-IP itself and overwrites any client-supplied copy,
    # so prefer that when present; it's a stronger guarantee than XFF here.
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(
    request: Request, bucket: str, window_seconds: int, max_attempts: int, message: str
) -> None:
    key = (bucket, _client_ip(request))
    now = time.monotonic()
    with _attempts_lock:
        attempts = [t for t in _attempts.get(key, []) if now - t < window_seconds]
        if len(attempts) >= max_attempts:
            _attempts[key] = attempts
            raise HTTPException(status_code=429, detail=message)
        attempts.append(now)
        _attempts[key] = attempts


def enforce_login_rate_limit(request: Request) -> None:
    _enforce_rate_limit(
        request,
        "login",
        LOGIN_WINDOW_SECONDS,
        LOGIN_MAX_ATTEMPTS,
        "Too many login attempts. Please wait a few minutes and try again.",
    )


def enforce_signup_rate_limit(request: Request) -> None:
    _enforce_rate_limit(
        request,
        "signup",
        SIGNUP_WINDOW_SECONDS,
        SIGNUP_MAX_ATTEMPTS,
        "Too many accounts created from this network. Please wait an hour and try again.",
    )
