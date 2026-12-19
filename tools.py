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
                "Get the weather (from Open-Meteo). ALWAYS use this tool for any question about the weather, "
                "temperature, rain, wind, or conditions; never answer weather questions from memory. "
                "Returns current conditions plus today's high/low and rain chance; set include_forecast for tomorrow too."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City name, optionally with state or country, e.g. 'Phoenix, AZ' or 'Paris, France'.",
                    },
                    "include_forecast": {
                        "type": "boolean",
                        "description": (
                            "Set true if the user asks about tomorrow, the next few days, or later. "
                            "Leave false for 'what's it like right now' or today's high/low."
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


# --- Weather: Open-Meteo (free, no API key) ---
#
# Open-Meteo's free API needs no account or key and allows ~10,000 calls/day for
# non-commercial use; data is CC BY 4.0, so replies mention it as the source.
# Place lookups are cached for good and results for 10 minutes to stay polite.

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_WEATHER_CACHE_SECONDS = 10 * 60

# Tests inject an httpx.MockTransport here; None means a real network client.
_weather_transport: httpx.BaseTransport | None = None

_wx_lock = Lock()
_wx_places: dict[str, dict] = {}  # normalized query -> place
_wx_cache: dict[tuple[str, bool], tuple[float, str]] = {}  # (lat,lon key, forecast?) -> (expires, text)

_US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york", "nc": "north carolina",
    "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas",
    "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming", "dc": "district of columbia",
}

_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy with rime frost",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "light freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "light freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light rain showers",
    81: "rain showers", 82: "heavy rain showers", 85: "light snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "severe thunderstorms with hail",
}

_COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]


class _WeatherUnavailable(Exception):
    """Carries a message that is safe to hand to the LLM."""


# For /status: the most recent weather failure (HTTP status or error type only, never request data).
last_weather_error: str | None = None


def _wx_note(error: str | None) -> None:
    global last_weather_error
    last_weather_error = error


def _wx_get(client: httpx.Client, url: str, **params) -> dict:
    host = httpx.URL(url).host
    try:
        response = client.get(url, params=params)
    except httpx.HTTPError as error:
        _wx_note(f"{type(error).__name__} reaching {host}")
        print(f"[weather] {type(error).__name__} reaching {host}")
        raise _WeatherUnavailable("The weather service could not be reached right now.")
    if response.status_code != 200:
        _wx_note(f"HTTP {response.status_code} from {host}")
        print(f"[weather] Open-Meteo returned HTTP {response.status_code} ({host})")
        raise _WeatherUnavailable("The weather service returned an error, so the weather is unavailable right now.")
    try:
        data = response.json()
    except ValueError:
        _wx_note(f"unreadable answer from {host}")
        raise _WeatherUnavailable("The weather service returned an unreadable answer.")
    _wx_note(None)
    return data


def _pick_place(results: list[dict], qualifier: str) -> dict:
    """Choose the best geocoding match; `qualifier` is the text after the comma (state/country)."""
    if not qualifier:
        return results[0]
    wanted = qualifier.strip().lower().rstrip(".")
    wanted_state = _US_STATES.get(wanted, wanted)
    for place in results:
        names = {
            str(place.get("admin1", "")).lower(),
            str(place.get("country", "")).lower(),
            str(place.get("country_code", "")).lower(),
        }
        if wanted in names or wanted_state in names:
            return place
    return results[0]


def _describe(code: object) -> str:
    return _WMO.get(code, "unsettled conditions") if isinstance(code, int) else "conditions unknown"


def _num(value: object):
    """Whole number for speech ("82", not "82.0")."""
    return round(value) if isinstance(value, (int, float)) else None


def _get_weather(location: str, include_forecast: bool = False) -> str:
    query = " ".join(str(location).split())
    if not query:
        return "No location was given. Ask the user which place they mean."
    name_part, _, qualifier = query.partition(",")
    name_part = name_part.strip()
    cache_key = query.lower()

    try:
        with httpx.Client(timeout=15, transport=_weather_transport) as client:
            with _wx_lock:
                place = _wx_places.get(cache_key)
            if not place:
                geo = _wx_get(client, _GEOCODE_URL, name=name_part, count=10, language="en", format="json")
                results = geo.get("results") or []
                if not results:
                    return f"No place was found matching '{query}'. Ask the user to be more specific."
                place = _pick_place(results, qualifier)
                with _wx_lock:
                    _wx_places[cache_key] = place

            lat, lon = place["latitude"], place["longitude"]
            where = ", ".join(str(p) for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)

            ckey = (f"{lat:.3f},{lon:.3f}", include_forecast)
            with _wx_lock:
                cached = _wx_cache.get(ckey)
            if cached and cached[0] > time.time():
                return cached[1]

            data = _wx_get(
                client,
                _FORECAST_URL,
                latitude=lat,
                longitude=lon,
                current="temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,wind_direction_10m,precipitation",
                daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                temperature_unit="fahrenheit",
                wind_speed_unit="mph",
                timezone="auto",
                forecast_days=2 if include_forecast else 1,
            )
    except _WeatherUnavailable as error:
        return f"{error} Tell the user plainly. Do not guess the weather."

    now = data.get("current") or {}
    if not now:
        return f"No current conditions were available for {where}."

    temp_f = _num(now.get("temperature_2m"))
    text = f"Weather in {where} (source: Open-Meteo): {_describe(now.get('weather_code'))}"
    if temp_f is not None:
        text += f", {temp_f}°F ({round((temp_f - 32) * 5 / 9)}°C)"
    feels = _num(now.get("apparent_temperature"))
    if feels is not None:
        text += f", feels like {feels}°F"
    if now.get("relative_humidity_2m") is not None:
        text += f", humidity {round(now['relative_humidity_2m'])}%"
    wind = _num(now.get("wind_speed_10m"))
    if wind is not None:
        direction = now.get("wind_direction_10m")
        compass = _COMPASS[round(direction / 45) % 8] if isinstance(direction, (int, float)) else None
        text += f", wind {wind} mph" + (f" from the {compass}" if compass else "")
    if (now.get("precipitation") or 0) > 0:
        text += ", precipitation falling"
    text += "."

    daily = data.get("daily") or {}
    labels = ["Today", "Tomorrow"]
    for index, label in enumerate(labels[: 2 if include_forecast else 1]):
        try:
            high, low = _num(daily["temperature_2m_max"][index]), _num(daily["temperature_2m_min"][index])
            outlook = _describe(daily["weather_code"][index])
            rain = (daily.get("precipitation_probability_max") or [None] * 2)[index]
        except (KeyError, IndexError, TypeError):
            continue
        text += f" {label}: high {high}°F, low {low}°F, {outlook}"
        if rain is not None:
            text += f", {round(rain)}% chance of rain"
        text += "."

    with _wx_lock:
        _wx_cache[ckey] = (time.time() + _WEATHER_CACHE_SECONDS, text)
    return text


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
