"""
Backend for the AI Research Agent.
Same steps as nnl.py: tools, llm, prompt, agent, executor.
"""

# %%
import os
import re
import time
import certifi
import requests
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain import hub
from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor

# %%
# Load environment variables from .env file (or from Render)
os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# %%
# Tools
search_tool = TavilySearchResults(max_results=2)

# %%
# Weather codes used by Open-Meteo
codes = {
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

headers = {"User-Agent": "ai-research-agent/1.0 (student project)"}


# %%
# Custom tool to fetch weather data (Open-Meteo, with MET Norway as a backup)
@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information (temperature, conditions, humidity) for a city.
    Input should be just the city name, for example: Paris
    """
    city = city.strip().strip("'\"")

    try:
        # Step 1: turn the city name into coordinates
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            headers=headers,
            timeout=10,
        ).json()

        if not geo.get("results"):
            return f"Could not find the city: {city}"

        place = geo["results"][0]

        temp = None
        humidity = None
        condition = None

        # Step 2: get the current weather from Open-Meteo (3 attempts)
        for attempt in range(3):
            try:
                weather = requests.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": place["latitude"],
                        "longitude": place["longitude"],
                        "current": "temperature_2m,relative_humidity_2m,weather_code",
                    },
                    headers=headers,
                    timeout=10,
                ).json()

                if "current" in weather:
                    current = weather["current"]
                    temp = current["temperature_2m"]
                    humidity = current["relative_humidity_2m"]
                    condition = codes.get(current["weather_code"], "Unknown")
                    break
            except Exception:
                pass
            time.sleep(1)

        # Step 3: if Open-Meteo refused, use MET Norway instead
        if temp is None:
            met = requests.get(
                "https://api.met.no/weatherapi/locationforecast/2.0/compact",
                params={
                    "lat": round(place["latitude"], 4),
                    "lon": round(place["longitude"], 4),
                },
                headers=headers,
                timeout=15,
            ).json()

            first = met["properties"]["timeseries"][0]["data"]
            temp = first["instant"]["details"]["air_temperature"]
            humidity = round(first["instant"]["details"].get("relative_humidity", 0))

            symbol = first["next_1_hours"]["summary"]["symbol_code"].lower()
            if "thunder" in symbol:
                condition = "Thunderstorm"
            elif "snow" in symbol or "sleet" in symbol:
                condition = "Snow"
            elif "rain" in symbol or "drizzle" in symbol:
                condition = "Rain"
            elif "fog" in symbol:
                condition = "Fog"
            elif "partlycloudy" in symbol:
                condition = "Partly cloudy"
            elif "cloudy" in symbol:
                condition = "Overcast"
            elif "clearsky" in symbol or "fair" in symbol:
                condition = "Clear sky"
            else:
                condition = "Overcast"

        return (
            f"City: {place['name']}, {place.get('country', '')}\n"
            f"Temperature: {temp}°C\n"
            f"Weather: {condition}\n"
            f"Humidity: {humidity}%"
        )

    except Exception as e:
        return f"Could not fetch weather data for {city}. Error: {e}"


# %%
# Initialize the llm
llm = ChatOpenAI(
    model="openrouter/free",
    openai_api_key=OPENAI_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
)

# %%
# Prompt
prompt = hub.pull("hwchase17/react")

# %%
# The tools
tools = [search_tool, get_weather_data]

# %%
# Creating the agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

# %%
# Executor (return_intermediate_steps lets app.py see the weather tool result)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=6,
    return_intermediate_steps=True,
)

# %%
# Words that tell us the question is about weather
weather_words = [
    "weather", "temperature", "forecast", "rain", "snow", "sunny",
    "cloud", "storm", "degrees", "hot", "cold", "humid", "fog",
]


def is_weather_question(text):
    text = text.lower()
    return any(word in text for word in weather_words)


# %%
# Functions used by app.py
def build_agent_executor():
    return agent_executor


def run_agent(executor, question):
    # Tell the agent to use the weather tool, not web search
    agent_input = question
    if is_weather_question(question):
        agent_input = (
            question
            + "\n\n(Important: for weather or temperature you MUST use the "
            "get_weather_data tool with the city name. Do not use web search for weather.)"
        )

    response = executor.invoke({"input": agent_input})

    # Keep the tool calls so app.py can find the weather result
    steps = []
    for action, observation in response["intermediate_steps"]:
        steps.append({
            "tool": action.tool,
            "input": str(action.tool_input),
            "result": str(observation),
        })

    # If the agent skipped the weather tool, call it ourselves
    used_weather_tool = any(
        s["tool"] == "get_weather_data" and "Temperature:" in s["result"]
        for s in steps
    )

    if is_weather_question(question) and not used_weather_tool:
        city_prompt = (
            "Which one city does this question want the weather for? "
            "Reply with ONLY the city name in English, or the word NONE.\n\n"
            f"Question: {question}\n\nAnswer: {response['output']}\n\nCity:"
        )
        city = llm.invoke(city_prompt).content.strip().splitlines()[0].strip("'\".,* ")

        if city and city.upper() != "NONE" and re.fullmatch(r"[\w\s'\-\.]+", city):
            result = get_weather_data.invoke({"city": city})
            if "Temperature:" in result:
                steps.append({"tool": "get_weather_data", "input": city, "result": result})

    return {"output": response["output"], "steps": steps}


# %%
if __name__ == "__main__":
    result = run_agent(
        agent_executor, "what is the capital of france ? and what is its temperature now"
    )
    print("\nFinal answer:", result["output"])
