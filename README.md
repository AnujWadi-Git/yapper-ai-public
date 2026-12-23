# Yapper AI — Public Multi-User Build

Work in progress. This folder is a separate project from the original
single-user `Yapper-AI-main` app, with its own git history, so a future
public deploy never risks pulling in unrelated files.

## Live

**https://yapper-ai-public.onrender.com** — Render free web service, auto-deploys
from `main` on every push. Cold-starts after ~15 min idle (free-tier behavior,
not a bug).

Gotcha hit once already: if you push code and change env vars close together,
the code-triggered deploy can start before the env var change lands, so the
live instance boots without the new value (saw this as `RuntimeError: Missing
JWT_SECRET` right after adding auth). Fix is just triggering one more manual
deploy after env vars are confirmed set. Worth a glance at `/auth/me` or
similar after any deploy that adds a new required env var.

## Status

- [x] Step 0: reviewed existing single-user codebase
- [x] RAG layer (`rag.py`) — local embeddings via `fastembed` (ONNX runtime,
      no PyTorch, fits the free 512MB instance), in-memory per-user chunk
      store, `/documents/upload` and `/documents` endpoints, retrieval
      injected into `/chat`.
- [x] Database (Postgres via Supabase free tier) + SQLAlchemy models +
      Alembic migrations — `users`, `conversations`, `messages` tables live.
      `pgvector` extension enabled for the later RAG persistence swap.
- [x] Deploy: Render (free web service) + Supabase (free Postgres)
- [x] Auth (signup/login, bcrypt, JWT in HttpOnly cookie, login rate limiting)
      — `/auth/signup`, `/auth/login`, `/auth/logout`, `/auth/me`. `/chat` and
      `/documents/*` now require a signed-in session; the `X-User-Id` stub is gone.
      Logout revokes the session token's `jti` in the `revoked_tokens` table, so it
      stays logged out across restarts and redeploys.
- [x] Conversation persistence — `/chat` now saves every user/assistant
      message to `conversations`/`messages`, keyed to the signed-in user.
      `GET /conversations` lists a user's threads, `GET
      /conversations/{id}/messages` loads one. History for a turn is loaded
      from the DB (not the client) once a `conversation_id` is passed, so a
      conversation now has real memory across requests, not just within one
      client-held array.
- [x] Disable ElevenLabs / SadTalker in this build, browser `SpeechSynthesis`
      only — both removed entirely from `main.py` (not just default-off);
      see Voice/video notes below.
- [x] Frontend: login/signup, conversation history sidebar, cold-start
      "waking up" banner. Verified the full signup → chat (with a real tool
      call) → new-chat → switch-conversation → logout flow in a real browser.
- [x] Per-user + shared rate limiting on `/chat` — 20 messages/user/day
      (DB-backed, resets at UTC midnight, no separate counter table); a
      distinct friendly message when OpenRouter's *shared* free-tier limit
      is hit, separate from hitting your own daily cap. See notes below.
- [x] End-to-end verification on free tiers, including hitting OpenRouter's
      shared rate limit on purpose — actually reproduced it (not simulated)
      and confirmed the graceful message end-to-end. See notes below.

## RAG layer notes

`rag.py` is process-local, in-memory storage keyed by `user_id`. It is not
persisted across restarts (and won't survive Render free-tier spin-downs).
Its `add_document` / `search` interface is designed to be swapped for a
`pgvector`-backed one in the same Supabase Postgres instance (extension
already enabled) — nothing in `main.py` needs to change beyond the import.
Not done yet; tracked above.

`user_id` now comes from the authenticated session (`auth.get_current_user_id`,
reading the `yapper_session` JWT cookie) — the old `X-User-Id` header stub is gone.

Embeddings run through `fastembed` (ONNX runtime, `BAAI/bge-small-en-v1.5`,
~50MB) instead of `sentence-transformers`/PyTorch — the original choice blew
past Render's free-tier 512MB RAM cap. First request that touches RAG
downloads the model from Hugging Face and caches it locally (one-time, free,
no ongoing API cost or rate limit).

## Database notes

Postgres is Supabase's free tier, reached through the Supavisor **transaction
pooler** (port 6543) rather than a direct connection — Supabase's direct
connections are IPv6-only on new projects, and Render's free tier is
IPv4-only.

Transaction-mode pooling doesn't support server-side prepared statements the
way a normal Postgres connection does. `statement_cache_size: 0` in
`db.py` alone isn't enough to fix this: asyncpg still auto-generates short,
sequential prepared-statement names (`__asyncpg_stmt_N__`) per connection
object, and since the pooler multiplexes many client connections onto few
backend server connections, two different clients can land on a backend
that already has a statement by that same auto-generated name from someone
else's session -- `DuplicatePreparedStatementError`. Fixed by also passing
`prepared_statement_name_func` so every prepared statement gets a globally
unique (uuid-based) name instead. Verified by hammering `/auth/login`
repeatedly with different failure paths in a row -- this reproduces reliably
without the fix and disappears with it.

Migrations: `alembic revision --autogenerate -m "..."` then `alembic upgrade
head`. `migrations/env.py` reads `DATABASE_URL` from `.env` and runs through
the sync `psycopg2` driver (the app itself uses `asyncpg`); both go through
the same pooler. psycopg2 doesn't hit the prepared-statement issue above
(different protocol), so migrations don't need the same workaround.

Models (`users`, `conversations`, `messages`) exist, are migrated, and are
now all in active use (see Conversation persistence notes below).

## Conversation persistence notes

`/chat` takes an optional `conversation_id`. Omit it to start a new
conversation (title auto-generated from the first message, truncated to 60
chars); pass one back to continue an existing thread. Ownership is checked
on every read/write in `conversations.py` (`get_owned_conversation`) --
a conversation that doesn't belong to the caller (or doesn't exist) returns
404, verified by testing one user against another's conversation ID directly.

Multi-turn history is now loaded from the database on each request instead
of trusted from the client -- previously the frontend held the whole
conversation array and sent it back every time, which meant history could
be edited/spoofed client-side and didn't survive a page reload. The `/chat`
request schema dropped the old client-supplied `history` field as a result.

## Rate limiting notes

Two independent limits, for two different problems:

**Per-user daily cap** (`conversations.DAILY_MESSAGE_LIMIT = 20`): counts
each user's own `role='user'` rows in `messages` since UTC midnight --
reuses the existing table instead of a separate counter, so it needs no
cron/cleanup job and survives restarts for free. `/chat` checks this before
doing any OpenRouter work, so a user who's already over their limit doesn't
cost a wasted upstream call. Verified by seeding 20 messages for a test user
directly in Postgres and confirming the 21st `/chat` call returns 429 with
`"You've reached today's limit of 20 messages..."`, while a second,
fresh user is unaffected (isolation, not a global counter).

**Shared OpenRouter free-tier limit**: this is a different failure and gets
different handling. `_post_openrouter` now raises a distinct
`OpenRouterRateLimited` when OpenRouter returns HTTP 429 *or* embeds a
`{"error": {"code": 429}}` in an HTTP 200 body (both happen in practice --
verified by reading a live OpenRouter response so this isn't a guess).
`safe_call_openrouter` catches that specifically and returns "Yapper is busy
right now, try again in a minute" as the assistant's reply -- a normal 200
chat response, not an HTTP error, so the frontend doesn't need special
handling beyond just showing it.

This was verified against the real shared limit, not simulated: fired a
burst of concurrent requests at a free OpenRouter model until it started
returning 429, then pointed `/chat` at that same model and confirmed the
"Yapper is busy" message came back end-to-end instead of a crash or raw
error. Reverted `OPENROUTER_MODEL` back to a working free model afterward.

## Voice/video notes

ElevenLabs and SadTalker are not just disabled by config in this build --
their code is gone from `main.py` (no `edge-tts`/`httpx`-to-ElevenLabs calls,
no `/video-status` endpoint, no background video-job thread, no `static/`
audio/video dirs). Both still exist in the original single-user
`Yapper-AI-main` project (and in this repo's git history before this
commit) for local-only use, per the cost math in the original brief: neither
has a free tier that survives real multi-user traffic. `index.html` calls
the browser's `SpeechSynthesis` API directly -- genuinely free, runs
client-side, no server involvement or rate limit regardless of traffic.

## Frontend notes

`index.html` is a single-page app now: an auth screen (login/signup toggle)
gates a chat screen (conversation sidebar + chat + sound-wave mark), switching on
whether `GET /auth/me` succeeds on load. All `fetch` calls use
`credentials: "same-origin"` so the session cookie rides along automatically
-- no manual token handling in JS, consistent with keeping the JWT out of
reach of XSS.

Cold start: on boot, if `/auth/me` hasn't resolved within ~2.5s, a banner
explains the free-tier server may be waking up from sleep, rather than the
page just looking broken/stuck.

`/chat`'s 401 (session expired) and 429 (rate limited, once Step 5 lands)
responses are both handled with a plain-language message instead of a raw
error or a crash -- per the "must be handled gracefully in the UI, not
hidden" requirement in the original brief.

## Known gap found during setup

The `.env` copied over from the original project has
`OPENROUTER_MODEL=openai/gpt-oss-20b:free`, which OpenRouter has since
deprecated (`This model is unavailable for free`). Pick a currently-free
model from https://openrouter.ai/models?max_price=0 before running `/chat`.
This is unrelated to the RAG work above — the retrieval/upload endpoints
were verified independently of the OpenRouter call.

## Explicitly out of scope for this build

Billing/monetization, admin dashboard, email verification, password reset,
SadTalker in the public build, ElevenLabs in the public build. Revisit only
if paying for infrastructure becomes an option.


## Voice

Yapper speaks its replies with a single high-quality voice from [Fish Audio](https://fish.audio) (ElevenLabs also works).
It is proxied through `POST /tts`, so the API key stays on the server, and it only turns on when a key is set.

- **Speaks as it writes.** `POST /chat/stream` streams the reply (server-sent events). The page sends each finished sentence
  to `/tts` (two at a time) and plays the audio in order, so speech starts after the first sentence instead of after the whole reply.
- **Short, spoken-style replies.** The system prompt keeps answers brief and free of markdown/emoji so they sound natural out loud.
- A toggle in the sidebar mutes the voice (saved per browser). If the voice provider runs out of quota, replies still appear as text.

Environment variables (set on Render; no code change):

| Variable | Purpose |
|---|---|
| `FISH_API_KEY` | Turns the voice on. Uses the free fair-use model `s3-pro-free` by default (`FISH_MODEL=s3-pro` to pay per use). |
| `FISH_VOICE_ID` | Voice from the Fish Voice Library. Default is "Paula" (friendly, clear, conversational). |
| `FISH_SPEED` | Speaking pace, default `1.12` (1.0 is the voice's natural speed). |
| `ELEVENLABS_API_KEY` (+ `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`) | Use ElevenLabs instead. Its free plan is non-commercial and needs attribution. |
| `TTS_USER_DAILY_CHARS` / `TTS_MONTHLY_CHAR_BUDGET` | Soft limits (defaults 3000 / 100000). In-memory; the provider's own quota is the real cap. |

## Weather (Open-Meteo + MET Norway backup, free, no key)

The `get_weather` tool uses [Open-Meteo](https://open-meteo.com): no account or API key, worldwide, about 10,000 calls a day for
non-commercial use. It returns current conditions (temperature in °F and °C, feels-like, humidity, wind, precipitation), today's
high/low and rain chance, and tomorrow's with `include_forecast`. "Phoenix, AZ" style place names work (US state abbreviations and
country names are used to pick the right match). Place lookups are cached for good and results for 10 minutes. Weather data is
CC BY 4.0, so replies name the source. Open-Meteo rate-limits per IP and shared hosting IPs (like Render's free tier) often get
HTTP 429, so [MET Norway](https://api.met.no) (also free and keyless; sends a User-Agent naming this repo, as their terms require)
takes over automatically, and Open-Meteo is skipped for 5 minutes after a 429. The backup reports "next 24 hours" high/low and
expected rain instead of a rain chance. If both fail the assistant says so instead of guessing. `/status` shows the last failure.

## AI providers (all free, automatic failover)

Chat uses OpenAI-style chat-completions APIs, tried in this order. A provider takes part only if its key is set; when one is
rate-limited, down, or misconfigured, the next is used automatically (with a cooldown so a failing one isn't hammered).
If every provider is limited, the user sees "Yapper is busy right now".

Free-tier quotas are **per model**, so `GROQ_MODEL` and `GEMINI_MODEL` take a comma-separated list and each model is tried in turn.

| Order | Provider | Env var (set on Render) | Models (override with) | Get a free key (no card) |
|---|---|---|---|---|
| 1 | Custom (any OpenAI-compatible API) | `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | `LLM_MODEL` | n/a |
| 2 | **Groq** (fastest) | `GROQ_API_KEY` | `GROQ_MODEL` (default `openai/gpt-oss-120b,openai/gpt-oss-20b`) | console.groq.com/keys |
| 3 | Google Gemini | `GEMINI_API_KEY` | `GEMINI_MODEL` (default `gemini-3.5-flash-lite,gemini-3.1-flash-lite`) | aistudio.google.com/apikey |
| 4 | OpenRouter | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL` (default `openrouter/free`) | openrouter.ai/keys |

Free-tier facts (from the providers' own docs, Dec 2026; they change often, so check the dashboards):

- **Groq free plan:** per model about 10 requests/min, **100 requests/day**, 8K tokens/min, 200K tokens/day. Only some models are
  on the free plan (e.g. `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`); older ones like `llama-3.3-70b-versatile`
  are not. Add more free models to `GROQ_MODEL` to raise the daily total.
- **Gemini free tier:** Flash / Flash-Lite models are free of charge, but exact limits are only shown in AI Studio and have been cut
  before. Free-tier content **may be used to improve Google's products**.
- **OpenRouter free:** about 50 requests/day in total.

Model names get retired: if a provider's logs show `HTTP 404`, set its `*_MODEL` variable to a current model. The startup log lists
the active providers and models.

## Keeping the free servers awake

- **Render** sleeps a free web service after 15 minutes without traffic. `.github/workflows/keep-awake.yml` pings `/healthz`
  every 5 minutes. GitHub may delay scheduled runs, so for a tighter guarantee also add a free external pinger:
  [UptimeRobot](https://uptimerobot.com) or [cron-job.org](https://cron-job.org) hitting
  `https://yapper-ai-public.onrender.com/healthz` every 5 minutes.
- **Supabase** pauses an idle free project after about a week; the same `/healthz` ping touches the database.
- **Render's free hours:** a free workspace gets about 750 instance-hours a month. One always-on service uses about 720, so
  this only fits if it is the only free web service in the workspace.

## Design

`DESIGN.md` is the design system (tokens, anti-"AI slop" rules, micro-interactions, checklist). Read it before changing the UI.
The page is a single `index.html`; the server hashes its inline script/style at startup for the Content-Security-Policy, so
restart the server after editing it locally.

## Google sign-in (optional, free)

1. In Google Cloud Console, open *Google Auth Platform*, set up the consent screen (External), then create an OAuth client of type *Web application*.
2. Add the authorised redirect URI `https://yapper-ai-public.onrender.com/auth/google/callback` (and `http://localhost:8000/auth/google/callback` for local runs).
3. Set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in Render's environment variables.

Until both are set, the Google button says it isn't set up yet. Apple sign-in is not built: it needs a paid Apple Developer account.
