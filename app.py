import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.predict import get_metrics, predict_first_innings


st.set_page_config(page_title="BashCast", page_icon="🏏", layout="wide")

st.title("🏏 BashCast")
st.caption("Dynamic first-innings BBL score prediction")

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
    st.header("Match setup")
    venue = st.selectbox("Venue", venues)
    batting_team = st.selectbox("Batting team", teams)
    opposition = st.selectbox(
        "Opposition team",
        [team for team in teams if team != batting_team],
    )

col1, col2, col3 = st.columns(3)
with col1:
    over = st.slider("Over (0-based)", 0, 19, 8)
    ball = st.slider("Ball in over", 1, 6, 6)
with col2:
    current_score = st.number_input("Current score", min_value=0, max_value=500, value=82, step=1)
    wickets_lost = st.number_input("Wickets lost", min_value=0, max_value=10, value=3, step=1)
with col3:
    horizon = st.select_slider("Prediction horizon", options=list(range(2, 11)), value=5)
    st.write(f"Predict **{horizon} overs** ahead")

st.subheader("Last completed ball")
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

runs_total = int(runs_batter + runs_extras)

if st.button("Predict final score", type="primary", use_container_width=True):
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
        "runs_total": runs_total,
        "is_wicket": int(is_wicket),
        "is_wide": int(is_wide),
        "is_noball": int(is_noball),
        "is_bye": int(is_bye),
        "is_legbye": int(is_legbye),
    }

    try:
        result = predict_first_innings(payload)
        st.success(f"Predicted score: **{result['predicted_score']}**")
        st.caption(
            f"Horizon: {result['horizon_type']} · "
            f"Current score: {result['current_score']}"
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        st.error(str(exc))

with st.expander("Model information"):
    metrics = get_metrics()
    if metrics:
        st.write(f"Winner: **{metrics.get('winner', 'Unknown')}**")
        test_metrics = metrics.get("test_metrics", {})
        if test_metrics:
            st.write(
                f"Held-out Test — RMSE: {test_metrics.get('RMSE', 0):.2f} runs, "
                f"MAE: {test_metrics.get('MAE', 0):.2f} runs"
            )
    else:
        st.write("Metrics summary is unavailable.")
