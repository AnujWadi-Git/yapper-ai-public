"""'Continue with Google': the server-side OAuth redirect flow (no third-party scripts).

Off until GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are set.
"""

import base64
import json
import os
import secrets
import time
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

import auth
from db import get_db
from models import User

router = APIRouter()

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
STATE_COOKIE = "g_state"
NO_PASSWORD = "!google"  # not a bcrypt hash, so password login can never match it


def _config() -> tuple[str, str]:
    return os.getenv("GOOGLE_CLIENT_ID", "").strip(), os.getenv("GOOGLE_CLIENT_SECRET", "").strip()


def _redirect_uri(request: Request) -> str:
    # Google only accepts addresses registered in the console, so a forged Host header gets nowhere.
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
    return f"{scheme}://{request.headers.get('host', request.url.netloc)}/auth/google/callback"


def _back(error: str | None = None) -> RedirectResponse:
    response = RedirectResponse(f"/?auth_error={error}" if error else "/", status_code=303)
    response.delete_cookie(STATE_COOKIE, path="/auth")
    return response


def read_id_token(id_token: str, client_id: str) -> str | None:
    """Return the verified email, or None.

    The token comes straight from Google's token endpoint over TLS, so (per OpenID Connect)
    the claims are checked without re-verifying the signature.
    """
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if claims["iss"] not in ("https://accounts.google.com", "accounts.google.com"):
            return None
        if claims["aud"] != client_id or claims["exp"] < time.time():
            return None
        if claims.get("email_verified") is not True:
            return None
        return claims["email"].strip().lower()
    except (IndexError, KeyError, ValueError, TypeError, AttributeError):
        return None


@router.get("/auth/providers")
async def providers():
    return {"google": all(_config())}


@router.get("/auth/google/start")
async def google_start(request: Request):
    client_id, client_secret = _config()
    if not (client_id and client_secret):
        return _back("google_off")
    state = secrets.token_urlsafe(32)
    query = urlencode(
        {
            "client_id": client_id,
            "redirect_uri": _redirect_uri(request),
            "response_type": "code",
            "scope": "openid email",
            "state": state,
            "prompt": "select_account",
        }
    )
    response = RedirectResponse(f"{AUTH_URL}?{query}", status_code=303)
    response.set_cookie(
        STATE_COOKIE, state, httponly=True, secure=auth.COOKIE_SECURE, samesite="lax", max_age=600, path="/auth"
    )
    return response


@router.get("/auth/google/callback")
async def google_callback(
    request: Request, code: str = "", state: str = "", db: AsyncSession = Depends(get_db)
):
    client_id, client_secret = _config()
    expected = request.cookies.get(STATE_COOKIE, "")
    if not (client_id and client_secret):
        return _back("google_off")
    if not code or not expected or not secrets.compare_digest(state.encode(), expected.encode()):
        return _back("google_failed")

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            token_response = await client.post(
                TOKEN_URL,
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": _redirect_uri(request),
                    "grant_type": "authorization_code",
                },
            )
        token_response.raise_for_status()
        email = read_id_token(token_response.json()["id_token"], client_id)
    except (httpx.HTTPError, KeyError, ValueError):
        return _back("google_failed")
    if not email:
        return _back("google_failed")

    user = await db.scalar(select(User).where(User.email == email))
    if user and user.password_hash != NO_PASSWORD:
        # Password signups don't prove the email is theirs, so never merge into one:
        # whoever made it would share the account with the real owner.
        return _back("use_password")
    if not user:
        try:
            auth.enforce_signup_rate_limit(request)
        except HTTPException:
            return _back("too_many")
        user = User(email=email, password_hash=NO_PASSWORD)
        db.add(user)
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            return _back("google_failed")
        await db.refresh(user)

    response = _back()
    auth.set_session_cookie(response, auth.create_access_token(str(user.id)))
    return response
