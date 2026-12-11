"""
Streamlit UI for the AI Research Agent.

When the answer involves live weather, the whole page transforms:
snow, rain, thunderstorms, a big sun, drifting clouds or fog.
"""

import random
import re

import streamlit as st
from main import build_agent_executor, run_agent

st.set_page_config(
    page_title="Research Agent",
    page_icon="🔍",
    layout="centered",
)

# Temperature (°C) at or below which any non-rainy weather turns into snow.
COLD_THRESHOLD = 0

# ---------- Base styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #14213D;
        --muted: #5B6783;
        --line: #D5DDF0;
        --accent: #2F5BEA;
        --accent-dark: #2449C7;
        --surface: #FFFFFF;
    }

    html, body, .stApp, .stApp * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(1100px 480px at 50% -8%, #E1E9FF 0%, #F6F8FD 60%);
        color: var(--ink);
    }

    #MainMenu, footer, header { visibility: hidden; }

    .block-container {
        max-width: 860px;
        padding-top: 4.5rem;
        padding-bottom: 4rem;
        position: relative;
        z-index: 2;
    }

    /* Hero */
    .hero { text-align: center; margin-bottom: 2.2rem; }
    .hero h1 {
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--ink);
        margin: 0 0 0.6rem 0;
        padding: 0;
        transition: color .4s ease;
    }
    .hero p {
        font-size: 1.2rem;
        line-height: 1.6;
        color: var(--muted);
        max-width: 620px;
        margin: 0 auto 1.2rem auto;
        transition: color .4s ease;
    }
    .pills { display: flex; gap: 0.6rem; justify-content: center; flex-wrap: wrap; }
    .pills span {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--accent);
        background: #E8EEFF;
        border: 1px solid #CBD8FF;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
    }

    /* Form container: remove default frame */
    div[data-testid="stForm"] {
        border: none;
        padding: 0;
        background: transparent;
    }

    /* Text input */
    div[data-baseweb="input"] {
        border-radius: 16px;
        border: 1.5px solid var(--line);
        background: var(--surface);
        box-shadow: 0 6px 20px rgba(20, 33, 61, 0.06);
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 4px rgba(47, 91, 234, 0.15), 0 6px 20px rgba(20, 33, 61, 0.06);
    }
    div[data-baseweb="input"] input {
        font-size: 1.2rem;
        padding: 1.05rem 1.2rem;
        color: var(--ink);
    }
    div[data-baseweb="input"] input::placeholder { color: #98A2BD; }

    /* Ask button (blue, no red) */
    div[data-testid="stFormSubmitButton"] button,
    .stButton button {
        background: var(--accent);
        border: none;
        border-radius: 16px;
        padding: 0.95rem 1rem;
        min-height: 3.4rem;
        box-shadow: 0 8px 20px rgba(47, 91, 234, 0.28);
        transition: background .15s ease, transform .1s ease, box-shadow .15s ease;
    }
    div[data-testid="stFormSubmitButton"] button p,
    .stButton button p {
        color: #FFFFFF;
        font-size: 1.15rem;
        font-weight: 700;
    }
    div[data-testid="stFormSubmitButton"] button:hover,
    .stButton button:hover {
        background: var(--accent-dark);
        border: none;
        box-shadow: 0 10px 24px rgba(47, 91, 234, 0.36);
    }
    div[data-testid="stFormSubmitButton"] button:active,
    .stButton button:active {
        background: var(--accent-dark);
        transform: translateY(1px);
    }
    div[data-testid="stFormSubmitButton"] button:focus:not(:active),
    .stButton button:focus:not(:active) {
        border: none;
        box-shadow: 0 0 0 4px rgba(47, 91, 234, 0.25);
    }

    /* Answer card */
    .st-key-answer_card {
        margin-top: 1.8rem;
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 5px solid var(--accent);
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        box-shadow: 0 10px 30px rgba(20, 33, 61, 0.07);
        animation: cardIn .6s ease both;
    }
    .answer-label {
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--ink);
        margin-bottom: 0.6rem;
    }
    .st-key-answer_card p,
    .st-key-answer_card li {
        font-size: 1.15rem;
        line-height: 1.75;
        color: var(--ink);
    }
    @keyframes cardIn {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Weather chip inside the answer card */
    .wx-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 1rem;
        font-weight: 700;
        color: var(--accent-dark);
        background: #EEF3FF;
        border: 1px solid #CBD8FF;
        padding: 0.4rem 0.95rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }

    /* Spinner + messages */
    div[data-testid="stSpinner"] p { font-size: 1.05rem; color: var(--muted); }
    div[data-testid="stAlert"] { border-radius: 14px; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Weather effects: CSS (static) ----------
FX_CSS = """
<style>
.fx-layer {
    position: fixed;
    inset: 0;
    pointer-events: none;
    overflow: hidden;
}
.fx-back  { z-index: 0; }
.fx-front { z-index: 5; }

/* ---------- Snow ---------- */
.flake {
    position: absolute;
    top: -8vh;
    color: #FFFFFF;
    text-shadow: 0 0 6px rgba(255, 255, 255, 0.9), 0 0 14px rgba(180, 215, 255, 0.8);
    animation: fall linear infinite;
    will-change: transform;
}
.flake span {
    display: inline-block;
    animation: sway ease-in-out infinite alternate;
}
@keyframes fall {
    from { transform: translateY(-8vh); }
    to   { transform: translateY(112vh); }
}
@keyframes sway {
    from { transform: translateX(-18px) rotate(-25deg); }
    to   { transform: translateX(18px) rotate(25deg); }
}
.snow-ground {
    position: absolute;
    left: -5%; right: -5%; bottom: -30px;
    height: 90px;
    background: radial-gradient(ellipse at 50% 100%, #FFFFFF 0%, rgba(255,255,255,0.85) 45%, rgba(255,255,255,0) 72%);
    filter: blur(6px);
    animation: groundIn 3s ease both;
}
@keyframes groundIn { from { opacity: 0; transform: translateY(40px); } to { opacity: 1; transform: translateY(0); } }

/* ---------- Rain ---------- */
.drop {
    position: absolute;
    top: -12vh;
    width: 2px;
    border-radius: 2px;
    background: linear-gradient(to bottom, rgba(255,255,255,0), rgba(214,232,255,0.85));
    rotate: 12deg;
    animation: rainfall linear infinite;
    will-change: transform;
}
@keyframes rainfall {
    from { transform: translateY(-12vh); }
    to   { transform: translateY(118vh); }
}

/* ---------- Lightning ---------- */
.flash {
    position: absolute;
    inset: 0;
    background: radial-gradient(circle at 60% 10%, rgba(255,255,255,0.95), rgba(220,230,255,0.5) 60%);
    opacity: 0;
    animation: lightning 7s infinite;
}
@keyframes lightning {
    0%, 90%, 100% { opacity: 0; }
    91%  { opacity: 0.85; }
    92%  { opacity: 0.05; }
    93.5% { opacity: 0.7; }
    96%  { opacity: 0; }
}

/* ---------- Sun ---------- */
.sun-rays {
    position: absolute;
    top: -210px; right: -210px;
    width: 620px; height: 620px;
    border-radius: 50%;
    background: repeating-conic-gradient(from 0deg, rgba(255,222,100,0.55) 0deg 6deg, rgba(255,222,100,0) 6deg 20deg);
    -webkit-mask-image: radial-gradient(circle, #000 28%, transparent 70%);
            mask-image: radial-gradient(circle, #000 28%, transparent 70%);
    animation: spin 70s linear infinite;
}
.sun {
    position: absolute;
    top: -90px; right: -90px;
    width: 380px; height: 380px;
    border-radius: 50%;
    background: radial-gradient(circle at 40% 40%, #FFFBD0 0%, #FFE066 40%, #FFB703 100%);
    box-shadow: 0 0 90px 50px rgba(255, 205, 60, 0.55), 0 0 220px 120px rgba(255, 190, 40, 0.25);
    animation: sunPulse 5s ease-in-out infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes sunPulse {
    0%, 100% { transform: scale(1); }
    50%      { transform: scale(1.06); }
}

/* ---------- Clouds ---------- */
.cloud {
    position: absolute;
    left: -320px;
    width: 220px; height: 70px;
    border-radius: 100px;
    background: #FFFFFF;
    filter: drop-shadow(0 10px 14px rgba(40, 60, 100, 0.12));
    animation: drift linear infinite;
}
.cloud::before, .cloud::after {
    content: "";
    position: absolute;
    background: inherit;
    border-radius: 50%;
}
.cloud::before { width: 100px; height: 100px; top: -48px; left: 32px; }
.cloud::after  { width: 130px; height: 130px; top: -68px; right: 26px; }
.cloud.dark { background: #7C8A9F; }
.cloud.storm { background: #4A5568; }
@keyframes drift {
    from { transform: translateX(0); }
    to   { transform: translateX(calc(100vw + 700px)); }
}

/* ---------- Fog ---------- */
.fog {
    position: absolute;
    left: -25%;
    width: 150%;
    height: 24%;
    background: linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,0.7), rgba(255,255,255,0));
    filter: blur(28px);
    animation: fogmove ease-in-out infinite alternate;
}
@keyframes fogmove {
    from { transform: translateX(-9%); }
    to   { transform: translateX(9%); }
}

@media (prefers-reduced-motion: reduce) {
    .fx-layer * { animation: none !important; }
}
</style>
"""
st.markdown(FX_CSS, unsafe_allow_html=True)

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>Research Agent</h1>
        <p>Ask anything. It searches the latest information on the web and checks
        live weather, then gives you one clear answer.</p>
        <div class="pills">
            <span>Latest web search</span>
            <span>Live weather</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# Cache the agent so it is built only once
@st.cache_resource
def get_executor():
    return build_agent_executor()


executor = get_executor()


# ------------------------------------------------------------------
# Weather helpers
# ------------------------------------------------------------------
THEMES = {
    # kind: (background gradient, light_text, emoji, label)
    "sunny":  ("linear-gradient(180deg, #7EC8FF 0%, #CDEBFF 55%, #FFF3C9 100%)", False, "☀️", "Sunny"),
    "partly": ("linear-gradient(180deg, #86C5F5 0%, #D3E9FA 60%, #F3F7FB 100%)", False, "⛅", "Partly cloudy"),
    "cloudy": ("linear-gradient(180deg, #9AA9BE 0%, #D5DDE8 60%, #EEF1F6 100%)", False, "☁️", "Cloudy"),
    "rain":   ("linear-gradient(180deg, #4F6580 0%, #8FA3BC 60%, #BCC9DA 100%)", True, "🌧️", "Rainy"),
    "storm":  ("linear-gradient(180deg, #232C3D 0%, #435069 60%, #5E6D87 100%)", True, "⛈️", "Thunderstorm"),
    "snow":   ("linear-gradient(180deg, #6F97CC 0%, #A9C7E8 55%, #DCEBF8 100%)", False, "❄️", "Snowy"),
    "fog":    ("linear-gradient(180deg, #AEB7C2 0%, #D3D9E0 60%, #EAEDF1 100%)", False, "🌫️", "Foggy"),
}


def extract_weather(steps):
    """Find the first successful weather lookup in the agent's tool calls."""
    for step in steps or []:
        if step.get("tool") != "get_weather_data":
            continue
        text = step.get("result", "")
        w = re.search(r"Weather:\s*(.+)", text)
        t = re.search(r"Temperature:\s*(-?\d+(?:\.\d+)?)", text)
        c = re.search(r"City:\s*(.+)", text)
        if not (w and t):
            continue
        return {
            "condition": w.group(1).strip(),
            "temp": float(t.group(1)),
            "city": c.group(1).strip().rstrip(",").strip() if c else "",
        }
    return None


def classify(condition: str, temp: float) -> str:
    """Map a weather description (and temperature) to a visual theme."""
    c = condition.lower()
    if "thunder" in c:
        kind = "storm"
    elif "snow" in c:
        kind = "snow"
    elif "rain" in c or "drizzle" in c:
        kind = "rain"
    elif "fog" in c:
        kind = "fog"
    elif "overcast" in c:
        kind = "cloudy"
    elif "partly" in c:
        kind = "partly"
    elif "clear" in c:
        kind = "sunny"
    else:
        kind = "cloudy"

    # Freezing day without rain: let it snow.
    if temp <= COLD_THRESHOLD and kind in ("sunny", "partly", "cloudy", "fog"):
        kind = "snow"
    return kind


def snow_html(rng, count=70):
    glyphs = ["❄", "❅", "❆", "•", "•"]
    out = ['<div class="fx-layer fx-front">']
    for _ in range(count):
        size = rng.uniform(10, 28)
        out.append(
            f'<div class="flake" style="left:{rng.uniform(0, 100):.1f}%;'
            f"font-size:{size:.0f}px;opacity:{rng.uniform(0.55, 1):.2f};"
            f"animation-duration:{rng.uniform(9, 20):.1f}s;"
            f'animation-delay:-{rng.uniform(0, 20):.1f}s;">'
            f'<span style="animation-duration:{rng.uniform(2.5, 6):.1f}s;'
            f'animation-delay:-{rng.uniform(0, 5):.1f}s;">{rng.choice(glyphs)}</span></div>'
        )
    out.append('<div class="snow-ground"></div></div>')
    return "".join(out)


def rain_html(rng, count=130):
    out = ['<div class="fx-layer fx-front">']
    for _ in range(count):
        out.append(
            f'<div class="drop" style="left:{rng.uniform(-5, 105):.1f}%;'
            f"height:{rng.uniform(18, 46):.0f}px;opacity:{rng.uniform(0.35, 0.85):.2f};"
            f"animation-duration:{rng.uniform(0.55, 1.1):.2f}s;"
            f'animation-delay:-{rng.uniform(0, 1.2):.2f}s;"></div>'
        )
    out.append("</div>")
    return "".join(out)


def clouds_html(rng, count, css_class="", top_range=(2, 60), scale_range=(0.8, 1.8)):
    out = []
    for _ in range(count):
        dur = rng.uniform(55, 120)
        out.append(
            f'<div class="cloud {css_class}" style="top:{rng.uniform(*top_range):.0f}%;'
            f"scale:{rng.uniform(*scale_range):.2f};opacity:{rng.uniform(0.75, 0.98):.2f};"
            f"animation-duration:{dur:.0f}s;"
            f'animation-delay:-{rng.uniform(0, dur):.0f}s;"></div>'
        )
    return "".join(out)


def fog_html(rng, count=5):
    out = ['<div class="fx-layer fx-front">']
    for i in range(count):
        out.append(
            f'<div class="fog" style="top:{8 + i * 18}%;opacity:{rng.uniform(0.5, 0.9):.2f};'
            f'animation-duration:{rng.uniform(14, 26):.0f}s;"></div>'
        )
    out.append("</div>")
    return "".join(out)


def effects_html(kind: str) -> str:
    rng = random.Random(kind)
    if kind == "snow":
        return snow_html(rng)
    if kind == "rain":
        back = '<div class="fx-layer fx-back">' + clouds_html(rng, 6, "dark", (-4, 22), (1.4, 2.2)) + "</div>"
        return back + rain_html(rng)
    if kind == "storm":
        back = '<div class="fx-layer fx-back">' + clouds_html(rng, 7, "storm", (-5, 24), (1.5, 2.4)) + "</div>"
        flash = '<div class="fx-layer fx-front"><div class="flash"></div></div>'
        return back + rain_html(rng, 170) + flash
    if kind == "sunny":
        return (
            '<div class="fx-layer fx-back"><div class="sun-rays"></div><div class="sun"></div>'
            + clouds_html(rng, 2, "", (55, 80), (0.7, 1.1))
            + "</div>"
        )
    if kind == "partly":
        return (
            '<div class="fx-layer fx-back"><div class="sun-rays"></div><div class="sun"></div>'
            + clouds_html(rng, 4, "", (8, 70), (1.0, 1.8))
            + "</div>"
        )
    if kind == "cloudy":
        return '<div class="fx-layer fx-back">' + clouds_html(rng, 10, "", (0, 75), (1.0, 2.2)) + "</div>"
    if kind == "fog":
        return fog_html(rng)
    return ""


def theme_css(kind: str) -> str:
    background, light_text, _, _ = THEMES[kind]
    css = f".stApp {{ background: {background} fixed !important; }}"
    if light_text:
        css += (
            ".hero h1 { color: #FFFFFF !important; }"
            ".hero p { color: #E3EAF5 !important; }"
        )
    return f"<style>{css}</style>"


# ---------- Input (Enter key or the Ask button both submit the form) ----------
with st.form("ask_form", clear_on_submit=False):
    question = st.text_input(
        "Question",
        placeholder="e.g. What are the latest news about AI, and what's the weather in Paris?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

# ---------- Run the agent ----------
if submitted:
    if not question.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Searching the latest information..."):
            try:
                st.session_state["result"] = run_agent(executor, question.strip())
            except Exception as e:
                st.session_state.pop("result", None)
                st.error(f"Something went wrong: {e}")

# ---------- Answer + weather scene ----------
result = st.session_state.get("result")
if result:
    weather = extract_weather(result.get("steps"))
    chip = ""

    if weather:
        kind = classify(weather["condition"], weather["temp"])
        _, _, emoji, label = THEMES[kind]
        st.markdown(theme_css(kind), unsafe_allow_html=True)
        st.markdown(effects_html(kind), unsafe_allow_html=True)
        place = f" · {weather['city']}" if weather["city"] else ""
        chip = (
            f'<div class="wx-chip"><span>{emoji}</span>'
            f'<span>{label} · {weather["temp"]:g}°C{place}</span></div>'
        )

    with st.container(border=True, key="answer_card"):
        if chip:
            st.markdown(chip, unsafe_allow_html=True)
        st.markdown('<div class="answer-label">Answer</div>', unsafe_allow_html=True)
        st.markdown(result["output"])