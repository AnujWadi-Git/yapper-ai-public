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


# --- Weather: Open-Meteo, with MET Norway as automatic backup (both free, no API key) ---
#
# Open-Meteo is primary. It rate-limits per IP address, and shared hosting IPs (like
# Render's free tier) often get HTTP 429, so MET Norway's locationforecast API (also
# free, keyless, worldwide) takes over when Open-Meteo refuses. Both are CC BY 4.0, so
# replies name the source. Place lookups are cached for good and results for 10 minutes.

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_METNO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
# MET Norway requires an identifying User-Agent (an app name plus a URL or contact). Not a personal email.
_METNO_HEADERS = {"User-Agent": "Yapper-AI/1.0 github.com/AnujWadi-Git/yapper-ai-public"}
_WEATHER_CACHE_SECONDS = 10 * 60

# Tests inject an httpx.MockTransport here; None means a real network client.
_weather_transport: httpx.BaseTransport | None = None

_om_down_until = 0.0  # after an Open-Meteo 429, skip it for a few minutes instead of retrying every time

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


def _value(node: object, *path: str):
    """Safe nested lookup: _value(d, "a", "b") -> d["a"]["b"] or None."""
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _describe(code: object) -> str:
    return _WMO.get(code, "unsettled conditions") if isinstance(code, int) else "conditions unknown"


def _num(value: object):
    """Whole number for speech ("82", not "82.0")."""
    return round(value) if isinstance(value, (int, float)) else None


def _compass(degrees: object):
    return _COMPASS[round(degrees / 45) % 8] if isinstance(degrees, (int, float)) else None


# ---- Source 1: Open-Meteo ----

def _fetch_open_meteo(client: httpx.Client, lat: float, lon: float, include_forecast: bool):
    """Returns (source, current, rows). Raises _WeatherUnavailable."""
    global _om_down_until
    if time.time() < _om_down_until:
        raise _WeatherUnavailable("Open-Meteo is cooling down after a rate limit.")
    try:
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
    except _WeatherUnavailable:
        if last_weather_error and "429" in last_weather_error:
            _om_down_until = time.time() + 5 * 60
        raise

    now = data.get("current") or {}
    if not now:
        raise _WeatherUnavailable("Open-Meteo had no current conditions.")
    current = {
        "desc": _describe(now.get("weather_code")),
        "temp_f": _num(now.get("temperature_2m")),
        "feels_f": _num(now.get("apparent_temperature")),
        "humidity": _num(now.get("relative_humidity_2m")),
        "wind_mph": _num(now.get("wind_speed_10m")),
        "wind_from": _compass(now.get("wind_direction_10m")),
        "wet": (now.get("precipitation") or 0) > 0,
    }
    daily = data.get("daily") or {}
    rows = []
    for index, label in enumerate(["Today", "Tomorrow"][: 2 if include_forecast else 1]):
        try:
            rows.append(
                {
                    "label": label,
                    "high": _num(daily["temperature_2m_max"][index]),
                    "low": _num(daily["temperature_2m_min"][index]),
                    "outlook": _describe(daily["weather_code"][index]),
                    "rain_chance": _num((daily.get("precipitation_probability_max") or [None, None])[index]),
                }
            )
        except (KeyError, IndexError, TypeError):
            continue
    return "Open-Meteo", current, rows


# ---- Source 2 (backup): MET Norway ----

_METNO_WORDS = [  # (substring of MET's symbol code, spoken description); first match wins
    ("thunder", "thunderstorms"), ("heavysnow", "heavy snow"), ("lightsnow", "light snow"), ("snow", "snow"),
    ("heavysleet", "heavy sleet"), ("lightsleet", "light sleet"), ("sleet", "sleet"),
    ("heavyrain", "heavy rain"), ("lightrain", "light rain"), ("rain", "rain"), ("fog", "foggy"),
    ("partlycloudy", "partly cloudy"), ("cloudy", "cloudy"), ("fair", "mostly clear"), ("clearsky", "clear sky"),
]


def _metno_desc(symbol: object) -> str:
    code = str(symbol or "").lower()
    showers = "showers" in code
    for key, words in _METNO_WORDS:
        if key in code:
            return words + (" showers" if showers and "rain" in key and "showers" not in words else "")
    return "unsettled conditions"


def _c_to_f(celsius: object):
    return celsius * 9 / 5 + 32 if isinstance(celsius, (int, float)) else None


def _fetch_met_norway(client: httpx.Client, lat: float, lon: float, include_forecast: bool):
    """Returns (source, current, rows). Raises _WeatherUnavailable."""
    try:
        response = client.get(_METNO_URL, params={"lat": round(lat, 4), "lon": round(lon, 4)}, headers=_METNO_HEADERS)
    except httpx.HTTPError as error:
        raise _WeatherUnavailable(f"MET Norway: {type(error).__name__}")
    if response.status_code != 200:
        raise _WeatherUnavailable(f"MET Norway: HTTP {response.status_code}")
    try:
        series = response.json()["properties"]["timeseries"]
        first = series[0]
    except (ValueError, KeyError, IndexError, TypeError):
        raise _WeatherUnavailable("MET Norway: unreadable answer")

    details = first["data"]["instant"]["details"]
    nxt = first["data"].get("next_1_hours") or first["data"].get("next_6_hours") or {}
    wind_ms = details.get("wind_speed")
    precip_mm = _value(nxt, "details", "precipitation_amount") or 0
    current = {
        "desc": _metno_desc(_value(nxt, "summary", "symbol_code")),
        "temp_f": _num(_c_to_f(details.get("air_temperature"))),
        "feels_f": None,  # MET doesn't provide a feels-like value
        "humidity": _num(details.get("relative_humidity")),
        "wind_mph": _num(wind_ms * 2.23694) if isinstance(wind_ms, (int, float)) else None,
        "wind_from": _compass(details.get("wind_from_direction")),
        "wet": precip_mm > 0,
    }

    # MET gives an hourly series, so summarise 24-hour windows from "now".
    rows = []
    labels = ["Next 24 hours", "The 24 hours after that"]
    for index, label in enumerate(labels[: 2 if include_forecast else 1]):
        window = series[index * 24 : index * 24 + 25]
        temps = [_c_to_f(_value(e, "data", "instant", "details", "air_temperature")) for e in window]
        temps = [t for t in temps if t is not None]
        if not temps:
            continue
        rain_mm = sum(
            (_value(e, "data", "next_1_hours", "details", "precipitation_amount") or 0) for e in window[:24]
        )
        symbols = [
            str(_value(e, "data", "next_6_hours", "summary", "symbol_code") or _value(e, "data", "next_1_hours", "summary", "symbol_code") or "")
            for e in window[::6]
        ]
        symbols = [x for x in symbols if x]
        common = max(set(symbols), key=symbols.count) if symbols else ""
        rows.append(
            {
                "label": label,
                "high": _num(max(temps)),
                "low": _num(min(temps)),
                "outlook": _metno_desc(common),
                "rain_chance": None,
                "rain_in": round(rain_mm / 25.4, 2),
            }
        )
    return "MET Norway", current, rows


# ---- Put it together ----

def _format_weather(where: str, source: str, current: dict, rows: list[dict]) -> str:
    text = f"Weather in {where} (source: {source}): {current['desc']}"
    temp_f = current["temp_f"]
    if temp_f is not None:
        text += f", {temp_f}°F ({round((temp_f - 32) * 5 / 9)}°C)"
    if current["feels_f"] is not None:
        text += f", feels like {current['feels_f']}°F"
    if current["humidity"] is not None:
        text += f", humidity {current['humidity']}%"
    if current["wind_mph"] is not None:
        text += f", wind {current['wind_mph']} mph" + (f" from the {current['wind_from']}" if current["wind_from"] else "")
    if current["wet"]:
        text += ", precipitation falling"
    text += "."

    for row in rows:
        text += f" {row['label']}: high {row['high']}°F, low {row['low']}°F, {row['outlook']}"
        if row.get("rain_chance") is not None:
            text += f", {row['rain_chance']}% chance of rain"
        elif row.get("rain_in"):
            text += f", about {row['rain_in']} inches of rain expected"
        text += "."
    return text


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

            failures = []
            result = None
            for fetch in (_fetch_open_meteo, _fetch_met_norway):
                try:
                    result = fetch(client, lat, lon, include_forecast)
                    break
                except _WeatherUnavailable as error:
                    # Keep the technical reason (e.g. "HTTP 429 from api.open-meteo.com") for /status.
                    reason = str(error)
                    failures.append(reason if reason.startswith("MET Norway") else (last_weather_error or reason))
            if result is None:
                _wx_note("; ".join(failures)[:200])
                print(f"[weather] all sources failed: {'; '.join(failures)[:200]}")
                raise _WeatherUnavailable("No weather service could be reached, so the weather is unavailable right now.")
            _wx_note(("backup used: " + failures[0]) if failures else None)
    except _WeatherUnavailable as error:
        return f"{error} Tell the user plainly. Do not guess the weather."

    source, current, rows = result
    text = _format_weather(where, source, current, rows)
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
