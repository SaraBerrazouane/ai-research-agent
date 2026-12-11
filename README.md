# AI Research Agent

A LangChain ReAct agent that searches the web and checks live weather, with a Streamlit interface that changes with the weather in the answer (snow, rain, storm, sun, clouds, fog).

**Live demo:** https://ai-research-agent-4-sufw.onrender.com/

The demo runs on a free Render instance, so the first load after a period of inactivity can take about a minute.

## How it works

The agent reasons step by step, picks a tool, reads the result and gives one final answer.

- **Tavily** for web search
- **Open-Meteo** for current weather, with **MET Norway** as a fallback
- **OpenRouter** for free LLMs
- **Streamlit** for the interface and animations

## Stack

Python, LangChain, ReAct agents, tool calling, LLM APIs, REST APIs, Streamlit, Render, Git.

## Run locally

```bash
conda create -n langagent python=3.11 -y

conda activate langagent

pip install -r requirements.txt
```

Create a `.env` file:

```
OPENAI_API_KEY=your_openrouter_key
TAVILY_API_KEY=your_tavily_key
```

Start the app:

```bash
streamlit run app.py
```

## Author

Sara Berrazouane
