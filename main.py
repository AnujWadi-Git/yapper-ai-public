import asyncio
import base64
import hashlib
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, EmailStr, field_validator
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

import auth
import conversations
import rag
import tts
from db import SessionLocal, get_db
from models import Conversation, Message, User
from tools import TOOL_SPECS, execute_tool_call

# Voice output is browser SpeechSynthesis only in this build (see README) --
# ElevenLabs and SadTalker are deliberately not part of the public product;
# both exist in the original single-user project for local-only use.

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = FastAPI(title="Yapper AI")

# Cookie-based auth means credentialed requests, which browsers refuse to
# pair with a wildcard origin -- so this must be a real allowlist, not "*".
_default_origins = "http://localhost:8000,http://127.0.0.1:8000,https://yapper-ai-public.onrender.com"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Security headers ----------

def _inline_hashes(tag: str) -> str:
    """CSP hashes for the page's inline <script>/<style> blocks, so those exact
    blocks are allowed without a blanket 'unsafe-inline'."""
    html = (BASE_DIR / "index.html").read_text(encoding="utf-8")
    hashes = []
    for match in re.finditer(rf"<{tag}[^>]*>(.*?)</{tag}>", html, re.S):
        digest = base64.b64encode(hashlib.sha256(match.group(1).encode("utf-8")).digest()).decode()
        hashes.append(f"'sha256-{digest}'")
    return " ".join(hashes)


CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        f"script-src 'self' {_inline_hashes('script')}",
        f"style-src 'self' {_inline_hashes('style')}",
        "style-src-attr 'unsafe-inline'",  # the few style="..." attributes in index.html
        "img-src 'self' data:",
        "font-src 'self' data:",  # Bebas Neue is embedded as a data: URL
        "connect-src 'self'",
        "media-src 'self' blob:",  # voice audio is played from a blob: URL
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)

STATIC_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    # The mic button needs microphone access for this origin only.
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=(), payment=(), usb=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}

NO_STORE_PREFIXES = ("/auth", "/chat", "/conversations", "/documents", "/tts")
DOCS_PREFIXES = ("/docs", "/redoc", "/openapi.json")  # Swagger UI loads CDN scripts; skip the strict CSP there


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    for name, value in STATIC_SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if not path.startswith(DOCS_PREFIXES):
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    if path.startswith(NO_STORE_PREFIXES):
        response.headers.setdefault("Cache-Control", "no-store")
    # Render terminates TLS in front of the app, so trust its forwarded scheme.
    if request.headers.get("x-forwarded-proto", request.url.scheme) == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


@app.on_event("startup")
def warn_if_model_may_not_support_tools() -> None:
    # The tool-use layer only works if OPENROUTER_MODEL can call functions.
    # We can't detect that reliably, so just surface the configured model.
    model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
    print(
        f"[tools] {len(TOOL_SPECS)} tool(s) registered; using model '{model}'. "
        "If the model does not support tool calling, tools are silently ignored. "
        "See https://openrouter.ai/models?supported_parameters=tools"
    )


class ChatRequest(BaseModel):
    text: str
    conversation_id: str | None = None


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: datetime


class SignupRequest(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def password_min_length(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("Password must be at least 8 characters.")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthResponse(BaseModel):
    email: str


SYSTEM_PROMPT = (
    "You are Yapper AI, a voice assistant. Everything you write is read aloud, so write the way a "
    "friendly, down-to-earth person talks: plain words, contractions like I'm, you're, that's, and "
    "short sentences. "
    "Keep replies SHORT. For casual messages and simple questions, answer in one or two sentences. "
    "Only go longer (a few sentences, up to about 80 words) when the user clearly asks for detail, "
    "an explanation, steps, or a plan. "
    "Lead with the answer, not with filler like 'Sure!' or 'Great question!'. "
    "Never use markdown, bullet points, headings, tables, emojis, or special symbols, because they "
    "sound wrong out loud. Write numbers and units the way you'd say them. "
    "If the user asks for code, put it in a code block. "
    "For anything about the weather, always use the get_weather tool, which reads AccuWeather, "
    "and say it's from AccuWeather. If it can't be reached, say so; never guess the weather. "
    "Ask a short follow-up question only when it really helps. "
    "If you are unsure, say so plainly instead of making things up."
)


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/healthz")
async def healthz(db: AsyncSession = Depends(get_db)):
    """Touch the database. Used by the keep-awake workflow so Supabase's free
    tier doesn't pause the project for inactivity. Returns no data."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception as error:
        # Log the cause (never returned to the caller) so a failing keep-awake
        # run can be diagnosed from the Render logs.
        print(f"[healthz] database check failed: {type(error).__name__}: {str(error)[:200]}")
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok"}


class TTSRequest(BaseModel):
    text: str


@app.get("/tts/status")
def tts_status():
    """Tells the page whether the optional premium voice is available (no secrets)."""
    return {"premium": tts.enabled(), "provider": tts.PROVIDER or None}


@app.post("/tts")
async def text_to_speech(payload: TTSRequest, user_id: str = Depends(auth.get_current_user_id)):
    try:
        audio = await tts.synthesize(user_id, payload.text)
    except tts.TTSError as error:
        raise HTTPException(status_code=error.status_code, detail=error.message)
    return Response(content=audio, media_type="audio/mpeg")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)



@app.post("/auth/signup", response_model=AuthResponse)
async def signup(
    payload: SignupRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)
):
    auth.enforce_signup_rate_limit(request)

    email = payload.email.strip().lower()

    # Deliberately vague: don't confirm whether an email is already registered.
    signup_failed = HTTPException(
        status_code=400,
        detail="We couldn't create an account with those details. "
        "If you've signed up before, try logging in instead.",
    )

    existing = await db.scalar(select(User).where(User.email == email))
    if existing:
        raise signup_failed

    user = User(email=email, password_hash=auth.hash_password(payload.password))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:
        # Two signups for the same email raced past the check above.
        await db.rollback()
        raise signup_failed
    await db.refresh(user)

    auth.set_session_cookie(response, auth.create_access_token(str(user.id)))
    return AuthResponse(email=user.email)


@app.post("/auth/login", response_model=AuthResponse)
async def login(
    payload: LoginRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)
):
    auth.enforce_login_rate_limit(request)

    email = payload.email.strip().lower()
    user = await db.scalar(select(User).where(User.email == email))
    if not user or not auth.verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    auth.set_session_cookie(response, auth.create_access_token(str(user.id)))
    return AuthResponse(email=user.email)


@app.post("/auth/logout")
async def logout(
    response: Response,
    session_token: str | None = Cookie(default=None, alias=auth.COOKIE_NAME),
    db: AsyncSession = Depends(get_db),
):
    if session_token:
        await auth.revoke_token(session_token, db)
    auth.clear_session_cookie(response)
    return {"ok": True}


@app.get("/auth/me", response_model=AuthResponse)
async def me(user_id: str = Depends(auth.get_current_user_id), db: AsyncSession = Depends(get_db)):
    user = await db.get(User, uuid.UUID(user_id))
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    return AuthResponse(email=user.email)


MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5MB -- guards the free-tier 512MB instance from an OOM


@app.post("/documents/upload")
async def upload_document(file: UploadFile, user_id: str = Depends(auth.get_current_user_id)):
    # Read one byte past the cap so an over-limit file is rejected without
    # ever buffering the full (potentially huge) upload in memory.
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Limit is {MAX_UPLOAD_BYTES // (1024 * 1024)}MB.",
        )
    try:
        result = await asyncio.to_thread(
            rag.document_store.add_document, user_id, file.filename or "document", content
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return result


@app.get("/documents")
def list_documents(user_id: str = Depends(auth.get_current_user_id)):
    return {"documents": rag.document_store.list_documents(user_id)}


async def _prepare_chat(request: "ChatRequest", user_id: str, db: AsyncSession, create: bool = True):
    """Validate a chat request. Returns (user_text, conversation_or_None, history).

    With create=False a brand-new conversation is NOT created yet (the streaming
    endpoint creates it only after a reply exists, so an abandoned stream leaves
    no empty conversation behind)."""
    user_text = request.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Text is required.")

    messages_today = await conversations.count_user_messages_today(db, user_id)
    if messages_today >= conversations.DAILY_MESSAGE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You've reached today's limit of {conversations.DAILY_MESSAGE_LIMIT} messages. "
                "Come back tomorrow for more!"
            ),
        )

    if request.conversation_id:
        conversation = await conversations.get_owned_conversation(db, request.conversation_id, user_id)
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        history = await conversations.load_history(db, conversation.id)
    elif create:
        conversation = await conversations.create_conversation(db, user_id, user_text)
        history = []
    else:
        conversation, history = None, []

    return user_text, conversation, history


@app.post("/chat")
async def chat(
    request: ChatRequest,
    user_id: str = Depends(auth.get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    user_text, conversation, history = await _prepare_chat(request, user_id, db)

    reply, tools_used = await safe_call_openrouter(user_text, history, user_id)

    conversations.save_message(db, conversation.id, "user", user_text)
    conversations.save_message(db, conversation.id, "assistant", reply)
    await db.commit()

    return {
        "reply": reply,
        "text": reply,
        "tools_used": tools_used,
        "conversation_id": str(conversation.id),
    }


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    user_id: str = Depends(auth.get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    """Same as /chat, but streams the reply as server-sent events so the page can
    start speaking the first sentence while the rest is still being written."""
    user_text, conversation, history = await _prepare_chat(request, user_id, db, create=False)
    conversation_id = conversation.id if conversation else None

    async def events():
        nonlocal conversation_id
        reply, tools_used, streamed_any, failed = "", [], False, False
        try:
            async for event in stream_chat_turn(user_text, history, user_id):
                if event["type"] == "final":
                    reply, tools_used = event["reply"], event["tools_used"]
                    break
                if event["type"] == "delta":
                    streamed_any = True
                elif event["type"] == "reset":
                    streamed_any = False
                yield _sse(event)
        except OpenRouterRateLimited as error:
            print(f"OpenRouter shared rate limit hit: {error}")
            reply, failed = "Yapper is busy right now, try again in a minute.", True
        except Exception as error:
            print(f"OpenRouter failed: {error}")
            reply, failed = "Sorry, I had trouble reaching my AI brain just now. Try again in a moment.", True

        if failed and streamed_any:
            yield _sse({"type": "reset"})  # drop any half-written text before the error message

        # Save with a session of our own: the request-scoped one may already be closed.
        async with SessionLocal() as session:
            if conversation_id is None:
                created = await conversations.create_conversation(session, user_id, user_text)
                conversation_id = created.id
            conversations.save_message(session, conversation_id, "user", user_text)
            conversations.save_message(session, conversation_id, "assistant", reply)
            await session.commit()

        yield _sse(
            {"type": "final", "reply": reply, "tools_used": tools_used, "conversation_id": str(conversation_id)}
        )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    user_id: str = Depends(auth.get_current_user_id), db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == uuid.UUID(user_id))
        .order_by(Conversation.created_at.desc())
    )
    return [
        ConversationSummary(id=str(c.id), title=c.title, created_at=c.created_at)
        for c in result.scalars().all()
    ]


@app.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
async def get_conversation_messages(
    conversation_id: str,
    user_id: str = Depends(auth.get_current_user_id),
    db: AsyncSession = Depends(get_db),
):
    conversation = await conversations.get_owned_conversation(db, conversation_id, user_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    result = await db.execute(
        select(Message).where(Message.conversation_id == conversation.id).order_by(Message.created_at)
    )
    return [
        MessageOut(role=m.role, content=m.content, created_at=m.created_at)
        for m in result.scalars().all()
    ]


class OpenRouterRateLimited(RuntimeError):
    """The shared OpenRouter free-tier rate limit was hit (not this user's own limit)."""


async def safe_call_openrouter(
    user_text: str, history: list[dict[str, str]], user_id: str
) -> tuple[str, list[str]]:
    try:
        return await call_openrouter(user_text, history, user_id)
    except OpenRouterRateLimited as error:
        print(f"OpenRouter shared rate limit hit: {error}")
        return ("Yapper is busy right now, try again in a minute.", [])
    except Exception as error:
        print(f"OpenRouter failed: {error}")
        return (
            "Sorry, I had trouble reaching my AI brain just now. Try again in a moment.",
            [],
        )


# Safety cap on LLM -> tool -> LLM round-trips within a single /chat turn.
MAX_TOOL_ROUNDS = 5


async def _build_messages(user_text: str, history: list[dict[str, str]], user_id: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    context_block = await asyncio.to_thread(rag.build_context_block, user_id, user_text)
    if context_block:
        messages.append({"role": "system", "content": context_block})

    messages.extend(clean_history(history))
    messages.append({"role": "user", "content": user_text})
    return messages


async def call_openrouter(
    user_text: str, history: list[dict[str, str]], user_id: str
) -> tuple[str, list[str]]:
    messages = await _build_messages(user_text, history, user_id)

    tools_used: list[str] = []  # names of tools called this turn, for the UI

    # LLM -> optional tool call(s) -> tool result(s) -> LLM, until a plain reply.
    for _ in range(MAX_TOOL_ROUNDS):
        message = await _post_openrouter(messages, use_tools=True)
        tool_calls = message.get("tool_calls")

        if not tool_calls:
            reply = clean_ai_text(message.get("content") or "")
            if not reply:
                raise RuntimeError("OpenRouter returned an empty reply.")
            return reply, tools_used

        # Record the assistant turn that asked for tools, then answer each call.
        messages.append(message)
        for tool_call in tool_calls:
            tools_used.append(tool_call.get("function", {}).get("name", "unknown"))
            result = await asyncio.to_thread(execute_tool_call, tool_call)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.get("id"),
                "content": result,
            })

    # Exhausted tool rounds; force one final text-only reply so TTS gets something.
    message = await _post_openrouter(messages, use_tools=False)
    return clean_ai_text(message.get("content") or ""), tools_used


# ---------- Streaming chat (speak while the reply is still being written) ----------

# Tests inject an httpx.MockTransport here; None means a real network client.
_openrouter_transport: httpx.AsyncBaseTransport | None = None


def _openrouter_headers() -> dict[str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise RuntimeError("Missing real OPENROUTER_API_KEY.")
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("APP_URL", "http://localhost:8000"),
        "X-Title": os.getenv("APP_NAME", "Yapper AI"),
    }


async def _stream_openrouter_round(messages: list[dict], use_tools: bool):
    """One LLM call, streamed. Yields ("delta", text) as tokens arrive, then
    ("message", assistant_message) once the round is complete."""
    payload = {
        "model": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 600,
        "stream": True,
    }
    if use_tools:
        payload["tools"] = TOOL_SPECS

    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=15.0), transport=_openrouter_transport
        ) as client:
            async with client.stream(
                "POST",
                "https://openrouter.ai/api/v1/chat/completions",
                headers=_openrouter_headers(),
                json=payload,
            ) as response:
                if response.status_code == 429:
                    raise OpenRouterRateLimited((await response.aread()).decode(errors="ignore")[:300])
                if response.status_code >= 400:
                    body = (await response.aread()).decode(errors="ignore")[:300]
                    raise RuntimeError(f"OpenRouter error {response.status_code}: {body}")

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # keep-alive comments and blank lines
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue

                    error = chunk.get("error")
                    if error:
                        if isinstance(error, dict) and error.get("code") == 429:
                            raise OpenRouterRateLimited(str(error))
                        raise RuntimeError(f"OpenRouter error: {error}")

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        yield ("delta", text)

                    for call in delta.get("tool_calls") or []:
                        entry = tool_calls.setdefault(
                            call.get("index", 0),
                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if call.get("id"):
                            entry["id"] = call["id"]
                        function = call.get("function") or {}
                        if function.get("name"):
                            entry["function"]["name"] += function["name"]
                        if function.get("arguments"):
                            entry["function"]["arguments"] += function["arguments"]
    except httpx.TimeoutException as error:
        raise RuntimeError("OpenRouter took too long to answer.") from error
    except httpx.RequestError as error:
        raise RuntimeError(f"Could not reach OpenRouter: {error}") from error

    message: dict = {"role": "assistant", "content": "".join(content_parts) or None}
    if tool_calls:
        ordered = [tool_calls[i] for i in sorted(tool_calls)]
        for number, call in enumerate(ordered):
            call["id"] = call["id"] or f"call_{number}"
            call["function"]["arguments"] = call["function"]["arguments"] or "{}"
        message["tool_calls"] = ordered
    yield ("message", message)


async def stream_chat_turn(user_text: str, history: list[dict[str, str]], user_id: str):
    """Run a chat turn, yielding event dicts:
    {"type": "delta", "text"}  a piece of the reply as it is written
    {"type": "reset"}          discard what was streamed so far (it was a preamble to a tool call)
    {"type": "tools", "tools"} tools are being used
    {"type": "final", "reply", "tools_used"}
    """
    messages = await _build_messages(user_text, history, user_id)
    tools_used: list[str] = []

    for _ in range(MAX_TOOL_ROUNDS):
        message: dict = {}
        streamed = False
        async for kind, value in _stream_openrouter_round(messages, use_tools=True):
            if kind == "delta":
                streamed = True
                yield {"type": "delta", "text": value}
            else:
                message = value

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            reply = clean_ai_text(message.get("content") or "")
            if not reply:
                # Some free models occasionally return nothing; surface that as a failure
                # (friendly message) instead of an empty chat bubble.
                raise RuntimeError("OpenRouter returned an empty reply.")
            yield {"type": "final", "reply": reply, "tools_used": tools_used}
            return

        if streamed:
            yield {"type": "reset"}
        messages.append(message)
        for tool_call in tool_calls:
            tools_used.append(tool_call.get("function", {}).get("name", "unknown"))
            result = await asyncio.to_thread(execute_tool_call, tool_call)
            messages.append({"role": "tool", "tool_call_id": tool_call.get("id"), "content": result})
        yield {"type": "tools", "tools": list(tools_used)}

    final_message = await _post_openrouter(messages, use_tools=False)
    yield {"type": "final", "reply": clean_ai_text(final_message.get("content") or ""), "tools_used": tools_used}


async def _post_openrouter(messages: list[dict], use_tools: bool) -> dict:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise RuntimeError("Missing real OPENROUTER_API_KEY.")

    model = os.getenv("OPENROUTER_MODEL", "openrouter/free")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("APP_URL", "http://localhost:8000"),
        "X-Title": os.getenv("APP_NAME", "Yapper AI"),
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 600,
    }
    if use_tools:
        payload["tools"] = TOOL_SPECS

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
            )
    except httpx.TimeoutException as error:
        raise RuntimeError("OpenRouter took too long to answer.") from error
    except httpx.RequestError as error:
        raise RuntimeError(f"Could not reach OpenRouter: {error}") from error

    if response.status_code == 429:
        raise OpenRouterRateLimited(response.text)

    if response.status_code >= 400:
        raise RuntimeError(f"OpenRouter error: {response.text}")

    data = response.json()

    # OpenRouter sometimes reports upstream provider errors (including rate
    # limits) inside a 200 response body instead of the HTTP status code.
    error = data.get("error")
    if error:
        if error.get("code") == 429:
            raise OpenRouterRateLimited(str(error))
        raise RuntimeError(f"OpenRouter error: {error}")

    return data["choices"][0]["message"]


def clean_ai_text(text: str) -> str:
    emoji_pattern = re.compile(
        "["
        "\U0001F1E6-\U0001F1FF"
        "\U0001F300-\U0001F5FF"
        "\U0001F600-\U0001F64F"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FAFF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text).strip()


def clean_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    cleaned = []

    for message in history[-10:]:
        role = message.get("role")
        content = message.get("content", "").strip()

        if role not in {"user", "assistant"} or not content:
            continue

        cleaned.append({"role": role, "content": content[:1200]})

    return cleaned

