"""
Backend for the AI Research Agent.

A ReAct agent that can search the web (Tavily) and fetch live weather
(Open-Meteo, with MET Norway as a fallback), powered by a free model
through OpenRouter.
"""

import os
import re
import time

import certifi
import requests
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

HTTP_HEADERS = {"User-Agent": "ai-research-agent/1.0 (student project)"}

WEATHER_KEYWORDS = (
    "weather", "temperature", "forecast", "rain", "snow", "sunny",
    "cloud", "storm", "degrees", "hot", "cold", "humid", "fog",
)

WEATHER_HINT = (
    "\n\n(Important: for any weather or temperature information you MUST use the "
    "get_weather_data tool with the city name. Do not use web search for weather.)"
)

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Fog", 51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
    56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain",
    66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Rain showers", 81: "Rain showers", 82: "Violent rain showers",
    85: "Snow showers", 86: "Snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}


# ------------------------------------------------------------------
# Weather providers
# ------------------------------------------------------------------
def _open_meteo_current(lat: float, lon: float) -> dict:
    """Current weather from Open-Meteo. Raises on any failure."""
    last_problem = "unknown error"
    for attempt in range(3):
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,weather_code",
                },
                headers=HTTP_HEADERS,
                timeout=10,
            )
            data = resp.json()
            current = data.get("current")
            if resp.status_code == 200 and current:
                return {
                    "temp": current["temperature_2m"],
                    "humidity": current["relative_humidity_2m"],
                    "condition": WEATHER_CODES.get(current["weather_code"], "Unknown"),
                }
            last_problem = f"HTTP {resp.status_code}: {data.get('reason', str(data)[:150])}"
        except Exception as e:
            last_problem = str(e)
        time.sleep(1 + attempt)
    raise RuntimeError(f"Open-Meteo failed ({last_problem})")


def _symbol_to_condition(symbol: str) -> str:
    """Convert a MET Norway symbol code to a label the app can classify."""
    s = symbol.lower()
    if "thunder" in s:
        return "Thunderstorm"
    if "snow" in s or "sleet" in s:
        return "Snow"
    if "rain" in s or "drizzle" in s:
        return "Rain"
    if "fog" in s:
        return "Fog"
    if "partlycloudy" in s:
        return "Partly cloudy"
    if "cloudy" in s:
        return "Overcast"
    if "fair" in s:
        return "Mainly clear"
    if "clearsky" in s:
        return "Clear sky"
    return "Overcast"


def _met_no_current(lat: float, lon: float) -> dict:
    """Current weather from MET Norway. Raises on any failure."""
    resp = requests.get(
        "https://api.met.no/weatherapi/locationforecast/2.0/compact",
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=HTTP_HEADERS,
        timeout=15,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"MET Norway failed (HTTP {resp.status_code})")

    first = resp.json()["properties"]["timeseries"][0]["data"]
    details = first["instant"]["details"]
    symbol = (
        first.get("next_1_hours", {}).get("summary", {}).get("symbol_code")
        or first.get("next_6_hours", {}).get("summary", {}).get("symbol_code")
        or "cloudy"
    )
    return {
        "temp": details["air_temperature"],
        "humidity": round(details.get("relative_humidity", 0)),
        "condition": _symbol_to_condition(symbol),
    }


# ------------------------------------------------------------------
# Tools
# ------------------------------------------------------------------
@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information (temperature, conditions, humidity) for a city.
    Input should be just the city name, for example: Paris
    """
    city = city.strip().strip("'\"")

    # Step 1: turn the city name into coordinates
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            headers=HTTP_HEADERS,
            timeout=10,
        ).json()
    except Exception as e:
        return f"Could not fetch weather data for {city}. Geocoding error: {e}"

    if not geo.get("results"):
        reason = geo.get("reason")
        if reason:
            return f"Could not fetch weather data for {city}. Geocoding error: {reason}"
        return f"Could not find the city: {city}"

    place = geo["results"][0]
    lat, lon = place["latitude"], place["longitude"]

    # Step 2: get the current weather, with a fallback provider
    problems = []
    data = None
    for provider in (_open_meteo_current, _met_no_current):
        try:
            data = provider(lat, lon)
            break
        except Exception as e:
            problems.append(str(e))
            print(f"[weather] {e}", flush=True)

    if data is None:
        return f"Could not fetch weather data for {city}. " + " | ".join(problems)

    return (
        f"City: {place['name']}, {place.get('country', '')}\n"
        f"Temperature: {data['temp']}°C\n"
        f"Weather: {data['condition']}\n"
        f"Humidity: {data['humidity']}%"
    )


# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------
def _build_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")  # holds the OpenRouter key
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY (your OpenRouter key) is missing in .env")
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL),
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0,
    )


_helper_llm = None


def _get_helper_llm() -> ChatOpenAI:
    global _helper_llm
    if _helper_llm is None:
        _helper_llm = _build_llm()
    return _helper_llm


def build_agent_executor() -> AgentExecutor:
    """Create the LLM, tools and ReAct agent."""
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError("TAVILY_API_KEY is missing in .env")

    llm = _build_llm()

    tools = [TavilySearchResults(max_results=2), get_weather_data]
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
        return_intermediate_steps=True,
    )


# ------------------------------------------------------------------
# Weather fallback
# ------------------------------------------------------------------
def _has_weather_step(steps) -> bool:
    for step in steps:
        if step["tool"] == "get_weather_data" and "Temperature:" in step["result"]:
            return True
    return False


def _mentions_weather(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in WEATHER_KEYWORDS)


def _find_city(question: str, answer: str) -> str | None:
    """Ask the model which city the weather part of the question is about."""
    prompt = (
        "A user asked a question and received an answer. "
        "If the user wants the current weather of one specific city, "
        "reply with ONLY that city name (English spelling, no country, no punctuation). "
        "If no single city is involved, reply with ONLY the word NONE.\n\n"
        f"Question: {question}\n\nAnswer: {answer}\n\nCity:"
    )
    try:
        reply = _get_helper_llm().invoke(prompt).content.strip()
    except Exception:
        return None

    first_line = reply.splitlines()[0].strip().strip("'\".,*") if reply else ""
    if not first_line or first_line.upper() == "NONE" or len(first_line) > 60:
        return None
    if not re.fullmatch(r"[\w\s'\-\.]+", first_line, flags=re.UNICODE):
        return None
    return first_line


def _ensure_weather_step(question: str, output: str, steps: list) -> list:
    """If the agent skipped the weather tool, call it ourselves so the page animates."""
    if _has_weather_step(steps) or not _mentions_weather(question):
        return steps

    city = _find_city(question, output)
    if not city:
        return steps

    result = get_weather_data.invoke({"city": city})
    if "Temperature:" in result:
        steps = steps + [
            {"tool": "get_weather_data", "input": city, "result": result}
        ]
    return steps


def run_agent(executor: AgentExecutor, question: str, retries: int = 2) -> dict:
    """
    Ask the agent a question.
    Returns {"output": str, "steps": [{"tool", "input", "result"}, ...]}.
    Retries on failure because free models are occasionally flaky.
    """
    last_error = None
    for _ in range(retries + 1):
        try:
            agent_input = question
            if _mentions_weather(question):
                agent_input = question + WEATHER_HINT

            response = executor.invoke({"input": agent_input})
            steps = [
                {
                    "tool": action.tool,
                    "input": str(action.tool_input),
                    "result": str(observation),
                }
                for action, observation in response.get("intermediate_steps", [])
            ]
            steps = _ensure_weather_step(question, response["output"], steps)
            return {"output": response["output"], "steps": steps}
        except Exception as e:
            last_error = e
    raise last_error


if __name__ == "__main__":
    executor = build_agent_executor()
    result = run_agent(
        executor, "what is the capital of france ? and what is its temperature now"
    )
    print("\nFinal answer:", result["output"])
