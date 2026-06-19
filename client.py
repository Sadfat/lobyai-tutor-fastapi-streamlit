"""
client.py — Streamlit Chat Frontend
======================================
Gunda LobyAI | FastAPI + Streamlit LLM Deployment
Author: Abubakar Jibrin Gunda (Sadfat)

Responsibility:
    Render a polished, conversational UI that sends user prompts to the
    FastAPI backend and displays model responses.  No model code lives here.

Run (after starting the FastAPI server):
    streamlit run client.py

Architecture note (DTA – Discovery):
    Streamlit's session_state is used to maintain conversation history
    within a single browser session.  For multi-session persistence,
    replace with a database (SQLite / Redis / Supabase).
"""

import time
import requests
import streamlit as st

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
API_BASE_URL = "http://localhost:8000"
CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
INFO_ENDPOINT = f"{API_BASE_URL}/info"
HEALTH_ENDPOINT = f"{API_BASE_URL}/"

APP_TITLE = "LobyAI Tutor"
APP_SUBTITLE = "Your AI Data Science & Python Mentor · Powered by TinyLlama"
AVATAR_USER = "🧑‍💻"
AVATAR_BOT = "🤖"

# ─────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — LobyAI brand palette
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Brand colours ── */
    :root {
        --loby-blue: #1A4FBA;
        --loby-gold: #F5A623;
        --loby-bg:   #F4F6FB;
    }

    /* Header banner */
    .loby-header {
        background: linear-gradient(135deg, var(--loby-blue) 0%, #0D2E72 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .loby-header h1 { margin: 0; font-size: 1.6rem; }
    .loby-header p  { margin: 0.2rem 0 0; font-size: 0.9rem; opacity: 0.85; }

    /* Metric cards in sidebar */
    .metric-card {
        background: white;
        border-left: 4px solid var(--loby-blue);
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    .metric-card .value { font-size: 1.2rem; font-weight: 700; color: var(--loby-blue); }

    /* Remove default Streamlit padding on chat messages */
    .stChatMessage { padding: 0.5rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # list of {role, content, latency_ms}

if "total_latency" not in st.session_state:
    st.session_state.total_latency = 0      # cumulative ms

if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0

if "backend_ok" not in st.session_state:
    st.session_state.backend_ok = None      # None = not checked yet

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def check_backend_health() -> bool:
    """Ping the FastAPI health endpoint."""
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=3)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def fetch_model_info() -> dict:
    """Retrieve model metadata from /info."""
    try:
        r = requests.get(INFO_ENDPOINT, timeout=5)
        if r.status_code == 200:
            return r.json()
    except requests.exceptions.RequestException:
        pass
    return {}


def send_message(user_message: str, max_new_tokens: int, temperature: float) -> dict:
    """
    POST the user's message to the FastAPI /chat endpoint.

    Returns the full JSON response dict on success, or a dict with
    'error' key on failure — keeps error handling out of the UI layer.
    """
    payload = {
        "message": user_message,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    try:
        t0 = time.perf_counter()
        response = requests.post(CHAT_ENDPOINT, json=payload, timeout=120)
        round_trip_ms = int((time.perf_counter() - t0) * 1000)

        if response.status_code == 200:
            data = response.json()
            data["round_trip_ms"] = round_trip_ms
            return data
        else:
            return {"error": f"API error {response.status_code}: {response.text}"}

    except requests.exceptions.ConnectionError:
        return {"error": "Cannot reach backend. Is `uvicorn main:app` running on port 8000?"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out (>120 s). The model may still be loading — try again shortly."}
    except Exception as exc:
        return {"error": f"Unexpected error: {str(exc)}"}

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Generation Settings")

    max_new_tokens = st.slider(
        "Max new tokens",
        min_value=32,
        max_value=512,
        value=256,
        step=32,
        help="Longer = richer answers but higher latency on CPU.",
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=1.5,
        value=0.7,
        step=0.05,
        help="Higher = more creative; lower = more deterministic.",
    )

    st.divider()

    # ── Backend status ──
    st.markdown("### 🔌 Backend Status")
    if st.button("Check connection"):
        st.session_state.backend_ok = check_backend_health()

    if st.session_state.backend_ok is True:
        st.success("✅ FastAPI backend reachable")
        info = fetch_model_info()
        if info:
            st.caption(f"**Model:** `{info.get('model_id', '—')}`")
            st.caption(f"**Version:** {info.get('version', '—')}")
    elif st.session_state.backend_ok is False:
        st.error("❌ Backend unreachable\n\nRun: `uvicorn main:app --port 8000`")
    else:
        st.info("Click **Check connection** to ping the API.")

    st.divider()

    # ── Session metrics ──
    st.markdown("### 📊 Session Metrics")
    avg_latency = (
        st.session_state.total_latency // st.session_state.turn_count
        if st.session_state.turn_count > 0 else 0
    )
    col1, col2 = st.columns(2)
    col1.metric("Turns", st.session_state.turn_count)
    col2.metric("Avg latency", f"{avg_latency} ms")

    st.divider()

    # ── Clear conversation ──
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.total_latency = 0
        st.session_state.turn_count = 0
        st.rerun()

    st.markdown(
        "<small>Built by **Gunda LobyAI** · Kano State, Nigeria</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# Header banner
# ─────────────────────────────────────────────
st.markdown(
    f"""
    <div class="loby-header">
        <h1>🤖 {APP_TITLE}</h1>
        <p>{APP_SUBTITLE}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Render conversation history
# ─────────────────────────────────────────────
if not st.session_state.messages:
    st.info(
        "👋 Welcome! Ask me anything about **data science, machine learning, or Python**. "
        "Try: *'Explain overfitting in simple terms'* or *'Write a pandas code to read a CSV file.'*"
    )

for msg in st.session_state.messages:
    avatar = AVATAR_USER if msg["role"] == "user" else AVATAR_BOT
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        # Show per-message latency for assistant turns
        if msg["role"] == "assistant" and msg.get("latency_ms"):
            st.caption(
                f"⚡ {msg['latency_ms']} ms inference · "
                f"~{msg.get('tokens_generated', '?')} tokens"
            )

# ─────────────────────────────────────────────
# Chat input
# ─────────────────────────────────────────────
user_input = st.chat_input("Ask LobyAI Tutor anything…")

if user_input:
    # 1. Render user bubble immediately
    with st.chat_message("user", avatar=AVATAR_USER):
        st.markdown(user_input)

    st.session_state.messages.append({"role": "user", "content": user_input, "latency_ms": 0})

    # 2. Call backend and render response
    with st.chat_message("assistant", avatar=AVATAR_BOT):
        with st.spinner("LobyAI Tutor is thinking…"):
            result = send_message(user_input, max_new_tokens, temperature)

        if "error" in result:
            st.error(result["error"])
            st.session_state.messages.append(
                {"role": "assistant", "content": f"⚠️ {result['error']}", "latency_ms": 0}
            )
        else:
            reply = result.get("response", "")
            latency = result.get("latency_ms", 0)
            tokens = result.get("tokens_generated", 0)

            st.markdown(reply)
            st.caption(f"⚡ {latency} ms inference · ~{tokens} tokens")

            # Update session state
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "latency_ms": latency, "tokens_generated": tokens}
            )
            st.session_state.total_latency += latency
            st.session_state.turn_count += 1
