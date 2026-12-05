import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FEATURE_COLUMNS = [
    "venue",
    "batting_team",
    "opposition",
    "over",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "is_wicket",
    "ball",
    "is_wide",
    "is_noball",
    "is_bye",
    "is_legbye",
    "legal_balls_bowled",
    "current_score",
    "wickets_lost",
    "is_dot",
    "is_four",
    "is_six",
    "wickets_remaining",
    "balls_remaining",
    "crr",
    "runs_last_12",
    "runs_last_30",
    "rr_last_12",
    "rr_last_30",
    "is_powerplay",
    "is_death_overs",
    "team_hist_avg_score",
    "opp_hist_avg_conceded",
    "horizon_overs",
]

CATEGORICAL_COLUMNS = ["venue", "batting_team", "opposition"]
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bbl_train.parquet"


def _as_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if result < minimum or result > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return result


def _as_flag(value: Any, name: str) -> int:
    if value in (0, 1, False, True, "0", "1"):
        return int(value)
    raise ValueError(f"{name} must be 0 or 1")


def _get(values: Mapping[str, Any], name: str, default: Any = None) -> Any:
    return values[name] if name in values and values[name] is not None else default


def _historical_defaults(batting_team: str, opposition: str) -> tuple[float, float]:
    """Load leakage-safe historical averages from the training parquet when available."""
    if not TRAIN_DATA_PATH.exists():
        return 160.0, 160.0

    frame = pd.read_parquet(TRAIN_DATA_PATH)
    required = {"batting_team", "opposition", "current_score", "opp_hist_avg_conceded", "team_hist_avg_score"}
    if not required.issubset(frame.columns):
        return 160.0, 160.0

    team_rows = frame.loc[frame["batting_team"].astype(str) == batting_team]
    opp_rows = frame.loc[frame["opposition"].astype(str) == opposition]

    team_avg = team_rows["team_hist_avg_score"].mean() if not team_rows.empty else frame["team_hist_avg_score"].mean()
    opp_avg = opp_rows["opp_hist_avg_conceded"].mean() if not opp_rows.empty else frame["opp_hist_avg_conceded"].mean()

    overall_team = frame["team_hist_avg_score"].mean()
    overall_opp = frame["opp_hist_avg_conceded"].mean()

    team_avg = overall_team if pd.isna(team_avg) else team_avg
    opp_avg = overall_opp if pd.isna(opp_avg) else opp_avg
    team_avg = 160.0 if pd.isna(team_avg) else float(team_avg)
    opp_avg = 160.0 if pd.isna(opp_avg) else float(opp_avg)
    return team_avg, opp_avg


def prepare_prediction_input(values: Mapping[str, Any]) -> pd.DataFrame:
    """Convert the existing API/Streamlit snapshot into a notebook-compatible feature row."""
    if not isinstance(values, Mapping):
        raise TypeError("values must be a mapping")

    venue = str(_get(values, "venue", "") or "").strip()
    batting_team = str(_get(values, "batting_team", _get(values, "batting_team_name", "")) or "").strip()
    opposition = str(_get(values, "opposition", _get(values, "opposition_team", "")) or "").strip()

    for name, text in (("venue", venue), ("batting_team", batting_team), ("opposition", opposition)):
        if not text:
            raise ValueError(f"{name} is required")
    if batting_team == opposition:
        raise ValueError("batting_team and opposition must be different teams")

    over = _as_int(_get(values, "over", 0), "over", 0, 19)
    ball = _as_int(_get(values, "ball", 1), "ball", 1, 6)
    current_score = _as_int(_get(values, "current_score", _get(values, "score", 0)), "current_score", 0, 500)
    wickets_lost = _as_int(_get(values, "wickets_lost", _get(values, "wickets", 0)), "wickets_lost", 0, 10)
    horizon_overs = _as_int(_get(values, "horizon_overs", _get(values, "horizon", 2)), "horizon_overs", 2, 10)

    is_wicket = _as_flag(_get(values, "is_wicket", 0), "is_wicket")
    is_wide = _as_flag(_get(values, "is_wide", 0), "is_wide")
    is_noball = _as_flag(_get(values, "is_noball", 0), "is_noball")
    is_bye = _as_flag(_get(values, "is_bye", 0), "is_bye")
    is_legbye = _as_flag(_get(values, "is_legbye", 0), "is_legbye")

    runs_batter = _as_int(_get(values, "runs_batter", _get(values, "last_ball_runs", 0)), "runs_batter", 0, 6)
    runs_extras = _as_int(_get(values, "runs_extras", _get(values, "last_ball_extras", 0)), "runs_extras", 0, 6)
    runs_total = runs_batter + runs_extras

    runs_last_12 = _as_int(_get(values, "runs_last_12", 0), "runs_last_12", 0, 500)
    runs_last_30 = _as_int(_get(values, "runs_last_30", 0), "runs_last_30", 0, 500)
    rr_last_12 = float(runs_last_12 / 2.0)
    rr_last_30 = float(runs_last_30 / 5.0)

    position_balls = (over * 6) + ball
    if position_balls > 120:
        raise ValueError("over and ball imply more than 120 legal balls")

    is_legal_ball = int(not (is_wide == 1 or is_noball == 1))
    legal_balls_bowled = position_balls - (1 - is_legal_ball)

    deliveries = pd.DataFrame([{
        "match_id": "snapshot_match",
        "innings": 1,
        "over": over,
        "ball": ball,
        "runs_total": runs_total,
        "runs_batter": runs_batter,
        "runs_extras": runs_extras,
        "is_wicket": is_wicket,
        "is_wide": is_wide,
        "is_noball": is_noball,
        "is_bye": is_bye,
        "is_legbye": is_legbye,
        "horizon_overs": horizon_overs,
    }])

    deliveries = add_match_state(deliveries)
    deliveries = add_rolling_and_phase_features(deliveries)
    derived = deliveries.iloc[-1]
    team_avg, opp_avg = _historical_defaults(batting_team, opposition)

    overs_bowled = legal_balls_bowled / 6.0
    crr = float(current_score / overs_bowled) if overs_bowled > 0 else 0.0

    row = {
        "venue": venue,
        "batting_team": batting_team,
        "opposition": opposition,
        "over": over,
        "runs_batter": runs_batter,
        "runs_extras": runs_extras,
        "runs_total": runs_total,
        "is_wicket": is_wicket,
        "ball": ball,
        "is_wide": is_wide,
        "is_noball": is_noball,
        "is_bye": is_bye,
        "is_legbye": is_legbye,
        "legal_balls_bowled": legal_balls_bowled,
        "current_score": current_score,
        "wickets_lost": wickets_lost,
        "is_dot": int(derived["is_dot"]),
        "is_four": int(derived["is_four"]),
        "is_six": int(derived["is_six"]),
        "wickets_remaining": max(0, 10 - wickets_lost),
        "balls_remaining": max(0, 120 - legal_balls_bowled),
        "crr": crr,
        "runs_last_12": float(runs_last_12),
        "runs_last_30": float(runs_last_30),
        "rr_last_12": rr_last_12,
        "rr_last_30": rr_last_30,
        "is_powerplay": int(over < 6),
        "is_death_overs": int(over >= 15),
        "team_hist_avg_score": team_avg,
        "opp_hist_avg_conceded": opp_avg,
        "horizon_overs": horizon_overs,
    }

    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("string")
    return frame


def add_match_state(deliveries: pd.DataFrame) -> pd.DataFrame:
    """Apply the feature-engineering notebook match-state formulas."""
    result = deliveries.copy()
    result["is_legal_ball"] = (~((result["is_wide"] == 1) | (result["is_noball"] == 1))).astype("int8")
    innings_group = result.groupby(["match_id", "innings"], sort=False)

    result["legal_balls_bowled"] = innings_group["is_legal_ball"].cumsum()
    result["balls_remaining"] = (120 - result["legal_balls_bowled"]).clip(lower=0)
    result["current_score"] = innings_group["runs_total"].cumsum()

    wicket_column = "wickets_in_ball" if "wickets_in_ball" in result else "is_wicket"
    result[wicket_column] = pd.to_numeric(result[wicket_column], errors="coerce").fillna(0)
    result["wickets_lost"] = innings_group[wicket_column].cumsum()
    result["wickets_remaining"] = (10 - result["wickets_lost"]).clip(lower=0)

    overs_bowled = result["legal_balls_bowled"] / 6.0
    result["crr"] = np.where(
        result["legal_balls_bowled"] > 0,
        result["current_score"] / overs_bowled,
        0.0,
    )
    result["is_dot"] = (result["runs_total"] == 0).astype("int8")
    result["is_four"] = (result["runs_batter"] == 4).astype("int8")
    result["is_six"] = (result["runs_batter"] == 6).astype("int8")
    return result


def add_rolling_and_phase_features(deliveries: pd.DataFrame) -> pd.DataFrame:
    """Apply the feature-engineering notebook rolling and phase formulas."""
    sort_columns = [column for column in ("date", "match_id", "innings", "over", "ball") if column in deliveries.columns]
    result = deliveries.sort_values(sort_columns, kind="stable").copy()

    for window, column in ((12, "runs_last_12"), (30, "runs_last_30")):
        result[column] = (
            result.groupby(["match_id", "innings"], sort=False)["runs_total"]
            .rolling(window=window, min_periods=1)
            .sum()
            .reset_index(level=[0, 1], drop=True)
        )

    for window, runs_column, balls_column, rate_column in (
        (12, "runs_last_12", "legal_balls_last_12", "rr_last_12"),
        (30, "runs_last_30", "legal_balls_last_30", "rr_last_30"),
    ):
        result[balls_column] = (
            result.groupby(["match_id", "innings"], sort=False)["is_legal_ball"]
            .rolling(window=window, min_periods=1)
            .sum()
            .reset_index(level=[0, 1], drop=True)
        )
        decimal_overs = result[balls_column] / 6.0
        result[rate_column] = np.where(
            decimal_overs > 0,
            result[runs_column] / decimal_overs,
            0.0,
        )

    result["is_powerplay"] = result["over"].lt(6).astype("int8")
    result["is_death_overs"] = result["over"].ge(15).astype("int8")
    return result


# Clear alias for callers that prefer the shorter browser-preprocessing name.
build_prediction_row = prepare_prediction_input



