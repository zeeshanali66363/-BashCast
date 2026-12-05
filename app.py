import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.predict import get_metrics, predict_first_innings


st.set_page_config(
    page_title="BashCast | First-Innings Predictor",
    page_icon="🏏",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #1f2937;
        --navy: #18324a;
        --muted: #64748b;
        --line: #dbe4ea;
        --surface: #ffffff;
        --surface-alt: #f6f8fa;
        --accent: #d95f25;
        --accent-dark: #a94318;
        --focus: #2563eb;
    }
    .stApp { background: #ffffff; }
    [data-testid="stHeader"] { background: #ffffff; border-bottom: 1px solid #edf1f4; }
    [data-testid="stSidebar"] { background: #f5f7f9; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] * { color: var(--ink); }
    .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1180px; }

    h1, h2, h3, p, label, span, div { color: var(--ink); }
    h1, h2, h3 { letter-spacing: -0.02em; }

    .hero {
        border: 1px solid var(--line);
        border-left: 6px solid var(--accent);
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        background: #ffffff;
        box-shadow: 0 5px 18px rgba(31, 41, 55, 0.07);
        margin-bottom: 1rem;
    }
    .hero-kicker { color: var(--accent-dark); font-size: 0.78rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; }
    .hero h1 { color: var(--navy); font-size: 2.25rem; margin: 0.15rem 0 0.35rem; }
    .hero p { color: var(--muted); margin: 0; }

    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 3px 12px rgba(31, 41, 55, 0.05);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--navy); }

    .section-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        margin: 0.25rem 0 1rem;
        box-shadow: 0 3px 12px rgba(31, 41, 55, 0.04);
    }
    .section-card h3 { color: var(--navy); margin: 0 0 0.8rem; font-size: 1.08rem; }

    .prediction-card {
        background: #fff4ec;
        border: 1px solid #ebb28f;
        border-left: 6px solid var(--accent);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 1rem 0;
    }
    .prediction-card h2, .prediction-card p { color: var(--navy); margin: 0; }
    .prediction-card h2 { color: var(--accent-dark); font-size: 2.2rem; }

    .stButton > button {
        border-radius: 10px;
        border: 1px solid var(--accent-dark);
        min-height: 48px;
        background: var(--accent);
        color: #ffffff;
        font-weight: 800;
    }
    .stButton > button:hover { background: var(--accent-dark); color: #ffffff; border-color: var(--accent-dark); }
    .stButton > button:focus-visible,
    button:focus-visible,
    [role="slider"]:focus-visible { outline: 3px solid rgba(37, 99, 235, 0.35); outline-offset: 2px; }

    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    [data-testid="stExpander"] { background: var(--surface-alt); border: 1px solid var(--line); border-radius: 12px; }
    [data-testid="stProgress"] > div > div > div { background: var(--accent); }
    hr { border-color: var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

teams = [
    "Adelaide Strikers",
    "Brisbane Heat",
    "Hobart Hurricanes",
    "Melbourne Renegades",
    "Melbourne Stars",
    "Perth Scorchers",
    "Sydney Sixers",
    "Sydney Thunder",
]
venues = [
    "Adelaide Oval",
    "ANZ Stadium, Sydney",
    "Bellerive Oval, Hobart",
    "Brisbane Cricket Ground",
    "Cazalys Stadium, Cairns",
    "Etihad Stadium, Melbourne",
    "GMHBA Stadium, South Geelong, Victoria",
    "Geelong Cricket Ground",
    "Heritage Bank Stadium, Carrara",
    "International Sports Stadium, Coffs Harbour",
    "Junction Oval, Melbourne",
    "Lavington Sports Oval, Albury",
    "Manuka Oval, Canberra",
    "Marvel Stadium, Melbourne",
    "Melbourne Cricket Ground",
    "Metricon Stadium, Carrara",
    "North Sydney Oval",
    "Perth Stadium",
    "Sydney Cricket Ground",
    "Sydney Showground Stadium",
    "Ted Summerton Reserve, Moe",
    "Traeger Park, Alice Springs",
    "University of Tasmania Stadium, Launceston",
    "WACA, Perth",
]

with st.sidebar:
    st.markdown("### Match context")
    st.caption("Configure the first innings")
    venue = st.selectbox("Venue", venues)
    batting_team = st.selectbox("Batting team", teams)
    opposition = st.selectbox("Opposition team", [team for team in teams if team != batting_team])
    st.divider()
    st.markdown("### Prediction setup")
    horizon = st.select_slider("Horizon", options=list(range(2, 11)), value=5)
    st.caption(f"Predict **{horizon} overs** ahead")

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">BBL Analytics · First Innings</div>
        <h1>🏏 BashCast</h1>
        <p>Professional first-innings score forecasting from live match state.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4)
over = col1.slider("Over (0-based)", 0, 19, 8)
ball = col2.slider("Ball in over", 1, 6, 6)
current_score = col3.number_input("Current score", min_value=0, max_value=500, value=82, step=1)
wickets_lost = col4.number_input("Wickets lost", min_value=0, max_value=10, value=3, step=1)

legal_balls_bowled = min((int(over) * 6) + int(ball), 120)
balls_remaining = max(0, 120 - legal_balls_bowled)
wickets_remaining = max(0, 10 - int(wickets_lost))
overs_bowled = legal_balls_bowled / 6.0
crr = current_score / overs_bowled if overs_bowled > 0 else 0.0


full_overs, rem_balls = divmod(balls_remaining, 6)
overs_available_str = f"{full_overs}.{rem_balls}"
k1, k2, k3, k4 = st.columns(4)
k1.metric("Overs available", overs_available_str)
k2.metric("Current run rate", f"{crr:.2f}")
k3.metric("Score", current_score)
k4.metric("Wickets in hand", wickets_remaining)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown("### Last completed ball")
left, middle, right = st.columns(3)
with left:
    runs_batter = st.selectbox("Runs off bat", list(range(7)), index=1)
    runs_extras = st.selectbox("Extras runs", list(range(7)), index=0)
with middle:
    is_wicket = st.checkbox("Wicket")
    is_wide = st.checkbox("Wide")
    is_noball = st.checkbox("No-ball")
with right:
    is_bye = st.checkbox("Bye")
    is_legbye = st.checkbox("Leg-bye")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown("### Recent scoring momentum")
recent1, recent2 = st.columns(2)
with recent1:
    runs_last_12 = st.number_input("Runs in last 12 balls", min_value=0, max_value=500, value=18, step=1)
    rr_last_12 = runs_last_12 / 2.0
    st.caption(f"Calculated run rate: **{rr_last_12:.2f}**")
with recent2:
    runs_last_30 = st.number_input("Runs in last 30 balls", min_value=0, max_value=500, value=42, step=1)
    rr_last_30 = runs_last_30 / 5.0
    st.caption(f"Calculated run rate: **{rr_last_30:.2f}**")
st.markdown('</div>', unsafe_allow_html=True)

payload = {
    "venue": venue,
    "batting_team": batting_team,
    "opposition": opposition,
    "over": int(over),
    "ball": int(ball),
    "current_score": int(current_score),
    "wickets_lost": int(wickets_lost),
    "horizon_overs": int(horizon),
    "runs_batter": int(runs_batter),
    "runs_extras": int(runs_extras),
    "is_wicket": int(is_wicket),
    "is_wide": int(is_wide),
    "is_noball": int(is_noball),
    "is_bye": int(is_bye),
    "is_legbye": int(is_legbye),
    "runs_last_12": int(runs_last_12),
    "runs_last_30": int(runs_last_30),
}

if st.button("Generate first-innings forecast", width="stretch", type="primary"):
    try:
        result = predict_first_innings(payload)
        st.session_state["bashcast_result"] = result
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.session_state.pop("bashcast_result", None)
        st.error(str(exc))

if "bashcast_result" in st.session_state:
    result = st.session_state["bashcast_result"]

    st.markdown(
        f"""
        <div class="prediction-card">
            <p>Predicted first-innings score</p>
            <h2>{result['predicted_score']} runs</h2>
            <p>{result['horizon_type']} horizon · Current score {result['current_score']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


