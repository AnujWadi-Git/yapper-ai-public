"""Tool-use layer for Yapper AI.

Register a tool by adding an entry to TOOL_SPECS (the JSON schema the LLM sees)
and a matching callable in TOOL_IMPLS (keyed by the same name). Implementations
are plain sync functions that take keyword args and return a string.

Tools run synchronously inside the /chat request, so keep them fast. Anything
that can take minutes does not belong here.
"""

import ast
import json
import operator
import os
import time
from datetime import datetime, timezone
from threading import Lock

import httpx

# --- Tool specifications (sent to the LLM via the OpenRouter `tools` field) ---

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current UTC date and time. Use when the user asks what time or date it is.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get the weather from AccuWeather. ALWAYS use this tool for any question about the weather, "
                "temperature, rain, wind, or conditions; never answer weather questions from memory. "
                "Returns current conditions, and today's high/low and outlook if include_forecast is true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, optionally with state or country, e.g. 'Phoenix, AZ' or 'Paris'.",
                    },
                    "include_forecast": {
                        "type": "boolean",
                        "description": (
                            "Set true if the user asks about later today, tonight, or today's high/low or outlook. "
                            "Leave false for 'what's it like right now'."
                        ),
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": (
                "Look up factual information about a topic, person, place, or thing on "
                "Wikipedia. Use for general knowledge questions the user asks about."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The topic to look up, e.g. 'Alan Turing' or 'photosynthesis'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a mathematical expression and return the result. Use for any "
                "arithmetic, so you never guess at math."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression, e.g. '(1234 * 5.5) / 3' or '2 ** 10'.",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount from one currency to another using live exchange rates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert."},
                    "from_currency": {"type": "string", "description": "3-letter code, e.g. 'USD'."},
                    "to_currency": {"type": "string", "description": "3-letter code, e.g. 'EUR'."},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": (
                "Search recent tech, startup, and science news headlines (from Hacker "
                "News) about a topic. Use for current tech events or trends that static "
                "knowledge would not cover."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search the news for, e.g. 'OpenAI' or 'quantum computing'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# --- Tool implementations (name -> sync callable returning a string) ---

def _get_current_time() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC")


# --- Weather: AccuWeather, always ---
#
# AccuWeather's free developer key allows ~50 calls/day in total, so: location
# lookups are cached for good, weather results for 15 minutes, and a daily call
# counter stops us before the quota is gone. If AccuWeather can't answer we say
# so; we deliberately do NOT fall back to a different weather source.

ACCUWEATHER_BASE = "https://dataservice.accuweather.com"
ACCUWEATHER_DAILY_CALL_BUDGET = int(os.getenv("ACCUWEATHER_DAILY_CALL_BUDGET", "45"))
_WEATHER_CACHE_SECONDS = 15 * 60

# Tests inject an httpx.MockTransport here; None means a real network client.
_accuweather_transport: httpx.BaseTransport | None = None

_aw_lock = Lock()
_aw_locations: dict[str, tuple[str, str]] = {}  # normalized query -> (location key, display name)
_aw_cache: dict[tuple[str, bool], tuple[float, str]] = {}  # (location key, forecast?) -> (expires, text)
_aw_calls: dict[str, int] = {}  # UTC date -> calls made


class _AccuWeatherUnavailable(Exception):
    """Carries a message that is safe to hand to the LLM (never contains the key)."""


def _aw_get(client: httpx.Client, path: str, api_key: str, **params) -> object:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _aw_lock:
        if _aw_calls.get(today, 0) >= ACCUWEATHER_DAILY_CALL_BUDGET:
            raise _AccuWeatherUnavailable(
                "AccuWeather's daily request limit has been reached, so the weather can't be fetched until tomorrow."
            )
        if today not in _aw_calls:
            _aw_calls.clear()  # a new day: forget yesterday's count
        _aw_calls[today] = _aw_calls.get(today, 0) + 1

    try:
        response = client.get(f"{ACCUWEATHER_BASE}{path}", params={"apikey": api_key, "language": "en-us", **params})
    except httpx.HTTPError:
        raise _AccuWeatherUnavailable("AccuWeather could not be reached right now.")

    if response.status_code in (401, 403):
        print(f"[weather] AccuWeather rejected the API key (HTTP {response.status_code})")
        raise _AccuWeatherUnavailable("The AccuWeather key on this server isn't working, so the weather is unavailable.")
    if response.status_code in (429, 503):
        raise _AccuWeatherUnavailable(
            "AccuWeather's request limit has been reached, so the weather can't be fetched right now."
        )
    if response.status_code != 200:
        print(f"[weather] AccuWeather returned HTTP {response.status_code}")
        raise _AccuWeatherUnavailable("AccuWeather returned an error, so the weather is unavailable right now.")
    try:
        return response.json()
    except ValueError:
        raise _AccuWeatherUnavailable("AccuWeather returned an unreadable answer.")


def _value(node: object, *path: str):
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _get_weather(location: str, include_forecast: bool = False) -> str:
    api_key = os.getenv("ACCUWEATHER_API_KEY", "").strip()
    if not api_key:
        return (
            "Weather is unavailable because the AccuWeather key isn't set up on this server. "
            "Tell the user you can't check the weather right now. Do not guess or use another source."
        )

    query = " ".join(str(location).split())
    if not query:
        return "No location was given. Ask the user which place they mean."
    cache_key = query.lower()

    try:
        with httpx.Client(timeout=15, transport=_accuweather_transport) as client:
            with _aw_lock:
                known = _aw_locations.get(cache_key)
            if known:
                location_key, where = known
            else:
                found = _aw_get(client, "/locations/v1/cities/search", api_key, q=query)
                if not isinstance(found, list) or not found:
                    return f"AccuWeather has no location matching '{query}'. Ask the user to be more specific."
                top = found[0]
                location_key = str(top.get("Key", ""))
                parts = [top.get("LocalizedName"), _value(top, "AdministrativeArea", "ID"), _value(top, "Country", "LocalizedName")]
                where = ", ".join(str(part) for part in parts if part)
                if not location_key:
                    return f"AccuWeather has no location matching '{query}'."
                with _aw_lock:
                    _aw_locations[cache_key] = (location_key, where)

            with _aw_lock:
                cached = _aw_cache.get((location_key, include_forecast))
            if cached and cached[0] > time.time():
                return cached[1]

            current = _aw_get(client, f"/currentconditions/v1/{location_key}", api_key, details="true")
            if not isinstance(current, list) or not current:
                return f"AccuWeather had no current conditions for {where}."
            now = current[0]

            temp_f, temp_c = _value(now, "Temperature", "Imperial", "Value"), _value(now, "Temperature", "Metric", "Value")
            feels_f = _value(now, "RealFeelTemperature", "Imperial", "Value")
            wind = _value(now, "Wind", "Speed", "Imperial", "Value")
            wind_dir = _value(now, "Wind", "Direction", "English")
            humidity = now.get("RelativeHumidity")

            text = f"Weather in {where} (source: AccuWeather): {now.get('WeatherText', 'conditions unknown')}"
            if temp_f is not None:
                text += f", {round(temp_f)}°F ({round(temp_c)}°C)" if temp_c is not None else f", {round(temp_f)}°F"
            if feels_f is not None:
                text += f", feels like {round(feels_f)}°F"
            if humidity is not None:
                text += f", humidity {humidity}%"
            if wind is not None:
                text += f", wind {round(wind)} mph" + (f" from the {wind_dir}" if wind_dir else "")
            if now.get("HasPrecipitation"):
                text += f", {str(now.get('PrecipitationType') or 'precipitation').lower()} falling"
            text += "."

            if include_forecast:
                forecast = _aw_get(client, f"/forecasts/v1/daily/1day/{location_key}", api_key, metric="false")
                day = (_value(forecast, "DailyForecasts") or [None])[0] if isinstance(forecast, dict) else None
                if day:
                    high, low = _value(day, "Temperature", "Maximum", "Value"), _value(day, "Temperature", "Minimum", "Value")
                    headline = _value(forecast, "Headline", "Text")
                    text += " Today:"
                    if high is not None and low is not None:
                        text += f" high {round(high)}°F, low {round(low)}°F;"
                    if _value(day, "Day", "IconPhrase"):
                        text += f" day {str(_value(day, 'Day', 'IconPhrase')).lower()};"
                    if _value(day, "Night", "IconPhrase"):
                        text += f" night {str(_value(day, 'Night', 'IconPhrase')).lower()};"
                    if headline:
                        text += f" outlook: {headline}"
                    text = text.rstrip(";") + "."

            with _aw_lock:
                _aw_cache[(location_key, include_forecast)] = (time.time() + _WEATHER_CACHE_SECONDS, text)
            return text
    except _AccuWeatherUnavailable as error:
        return f"{error} Tell the user plainly. Do not guess the weather or use another source."


def _search_wikipedia(query: str) -> str:
    # Uses the free Wikipedia REST summary API (no API key required).
    with httpx.Client(timeout=15, follow_redirects=True) as client:
        # Resolve the query to a page title first, then fetch its summary.
        search = client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 1,
                "format": "json",
            },
            headers={"User-Agent": "Yapper-AI/1.0"},
        ).json()
        hits = search.get("query", {}).get("search") or []
        if not hits:
            return f"No Wikipedia article found for '{query}'."

        title = hits[0]["title"]
        summary = client.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
            headers={"User-Agent": "Yapper-AI/1.0"},
        ).json()

    extract = summary.get("extract")
    if not extract:
        return f"No summary available for '{title}'."
    return f"{title}: {extract}"


# Safe arithmetic: only these AST node/operator types are allowed. No names,
# calls, or attribute access, so there is no code-execution surface.
_MATH_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_math_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _MATH_OPS:
        return _MATH_OPS[type(node.op)](_eval_math_node(node.left), _eval_math_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _MATH_OPS:
        return _MATH_OPS[type(node.op)](_eval_math_node(node.operand))
    raise ValueError("unsupported expression")


def _calculate(expression: str) -> str:
    try:
        result = _eval_math_node(ast.parse(expression, mode="eval").body)
    except Exception:
        return f"Could not evaluate '{expression}'. Use only numbers and + - * / // % ** ( )."
    return f"{expression} = {result}"


def _convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    src = from_currency.upper()
    dst = to_currency.upper()
    # Free, no-key exchange rate API.
    with httpx.Client(timeout=15) as client:
        data = client.get(f"https://open.er-api.com/v6/latest/{src}").json()

    if data.get("result") != "success":
        return f"Could not get exchange rates for '{src}'."
    rate = (data.get("rates") or {}).get(dst)
    if rate is None:
        return f"Unknown currency '{dst}'."

    converted = amount * rate
    return f"{amount} {src} = {converted:.2f} {dst} (rate {rate})."


def _search_news(query: str) -> str:
    # Uses the free Hacker News (Algolia) search API (no API key required).
    with httpx.Client(timeout=15) as client:
        resp = client.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": query, "tags": "story", "hitsPerPage": 5},
            headers={"User-Agent": "Yapper-AI/1.0"},
        )

    try:
        hits = resp.json().get("hits") or []
    except ValueError:
        return f"News service returned an unexpected response for '{query}'."

    lines = []
    for hit in hits:
        title = (hit.get("title") or "").strip()
        if not title:
            continue
        date = (hit.get("created_at") or "")[:10]  # YYYY-MM-DD
        points = hit.get("points", 0)
        lines.append(f"- {title} ({points} points, {date})")

    if not lines:
        return f"No recent tech news found for '{query}'."
    return f"Recent tech news for '{query}':\n" + "\n".join(lines)


TOOL_IMPLS = {
    "get_current_time": _get_current_time,
    "get_weather": _get_weather,
    "search_wikipedia": _search_wikipedia,
    "calculate": _calculate,
    "convert_currency": _convert_currency,
    "search_news": _search_news,
}


def execute_tool_call(tool_call: dict) -> str:
    """Run one tool call from the LLM and return a string result.

    `tool_call` is an OpenRouter/OpenAI tool_call object:
    {"id": ..., "function": {"name": ..., "arguments": "<json string>"}}
    Never raises; failures come back as a string the LLM can read and recover from.
    """
    name = tool_call.get("function", {}).get("name", "")
    raw_args = tool_call.get("function", {}).get("arguments") or "{}"

    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return f"Error: unknown tool '{name}'."

    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError:
        return f"Error: could not parse arguments for '{name}': {raw_args}"

    try:
        return str(impl(**args))
    except Exception as error:  # noqa: BLE001 - surface any failure back to the LLM
        return f"Error running '{name}': {error}"
