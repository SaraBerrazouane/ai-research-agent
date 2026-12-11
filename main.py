"""
Backend for the AI Research Agent.

A ReAct agent that can search the web (Tavily) and fetch live weather
(Open-Meteo), powered by a free model through OpenRouter.
"""

import os

import certifi
import requests
from dotenv import load_dotenv
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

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
# Tools
# ------------------------------------------------------------------
@tool
def get_weather_data(city: str) -> str:
    """
    ALWAYS use this tool for current weather, temperature or conditions in a city.
    Input should be just the city name, for example: Paris
    """
    # Keep only the city name: "Ottawa, Canada" -> "Ottawa"
    city = city.split(",")[0].strip().strip("'\"")
    headers = {"User-Agent": "ai-research-agent/1.0"}

    try:
        # Step 1: turn the city name into coordinates
        geo_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            headers=headers,
            timeout=15,
        )
        geo_response.raise_for_status()
        geo = geo_response.json()

        if not geo.get("results"):
            return f"Could not find the city: {city}"

        place = geo["results"][0]

        # Step 2: get the current weather for those coordinates
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,weather_code",
            },
            headers=headers,
            timeout=15,
        )
        weather_response.raise_for_status()
        current = weather_response.json()["current"]

        return (
            f"City: {place['name']}, {place.get('country', '')}\n"
            f"Temperature: {current['temperature_2m']}°C\n"
            f"Weather: {WEATHER_CODES.get(current['weather_code'], 'Unknown')}\n"
            f"Humidity: {current['relative_humidity_2m']}%"
        )

    except Exception as e:
        return f"Could not fetch weather data for {city}. Error: {e}"

# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------
EXTRA_RULES = """IMPORTANT RULES:
- For ANY question about the current weather, temperature or conditions in a city, you MUST use the get_weather_data tool with just the city name. Never use web search for weather.
- Use web search only for news and facts you do not already know.

Begin!"""


def build_agent_executor() -> AgentExecutor:
    """Create the LLM, tools and ReAct agent."""
    api_key = os.getenv("OPENAI_API_KEY")  # holds the OpenRouter key
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY (your OpenRouter key) is missing in .env")
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError("TAVILY_API_KEY is missing in .env")

    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL),
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0,
    )

    tools = [TavilySearchResults(max_results=2), get_weather_data]

    base_prompt = hub.pull("hwchase17/react")
    prompt = PromptTemplate.from_template(
        base_prompt.template.replace("Begin!", EXTRA_RULES)
    )

    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
        return_intermediate_steps=True,
    )


def run_agent(executor: AgentExecutor, question: str, retries: int = 2) -> dict:
    """
    Ask the agent a question.
    Returns {"output": str, "steps": [{"tool", "input", "result"}, ...]}.
    Retries on failure because free models are occasionally flaky.
    """
    last_error = None
    for _ in range(retries + 1):
        try:
            response = executor.invoke({"input": question})
            steps = [
                {
                    "tool": action.tool,
                    "input": str(action.tool_input),
                    "result": str(observation),
                }
                for action, observation in response.get("intermediate_steps", [])
            ]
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
