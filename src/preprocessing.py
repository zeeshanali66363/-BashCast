import sys
import logging
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import math
import numpy as np
import pandas as pd

LOGGER = logging.getLogger("bbl_cleaning")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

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
    """
    Convert browser or API input into one model-ready first-innings delivery row.

    Required: venue, batting_team, opposition, over, ball, current_score,
    wickets_lost, and horizon_overs. over is 0-based; ball is the ball number
    within the over (1-6). wicket/last-ball fields describe the last completed ball.
    """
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

    legal_balls_bowled = (over * 6) + ball
    if legal_balls_bowled > 120:
        raise ValueError("over and ball imply more than 120 legal balls")

    balls_remaining = max(0, 120 - legal_balls_bowled)
    wickets_remaining = max(0, 10 - wickets_lost)

    is_wicket = _as_flag(_get(values, "is_wicket", 0), "is_wicket")
    is_wide = _as_flag(_get(values, "is_wide", 0), "is_wide")
    is_noball = _as_flag(_get(values, "is_noball", 0), "is_noball")
    is_bye = _as_flag(_get(values, "is_bye", 0), "is_bye")
    is_legbye = _as_flag(_get(values, "is_legbye", 0), "is_legbye")

    runs_batter = _as_int(_get(values, "runs_batter", _get(values, "last_ball_runs", 0)), "runs_batter", 0, 6)
    runs_extras = _as_int(_get(values, "runs_extras", _get(values, "last_ball_extras", 0)), "runs_extras", 0, 6)
    runs_total = _as_int(_get(values, "runs_total", runs_batter + runs_extras), "runs_total", 0, 12)

    is_four = _as_flag(_get(values, "is_four", int(runs_batter == 4)), "is_four")
    is_six = _as_flag(_get(values, "is_six", int(runs_batter == 6)), "is_six")
    is_dot = _as_flag(_get(values, "is_dot", int(runs_total == 0)), "is_dot")

    overs_bowled = legal_balls_bowled / 6.0
    crr = float(current_score / overs_bowled) if overs_bowled > 0 else 0.0

    runs_last_12 = float(_get(values, "runs_last_12", min(current_score, 12)))
    runs_last_30 = float(_get(values, "runs_last_30", min(current_score, 30)))
    rr_last_12 = float(_get(values, "rr_last_12", crr))
    rr_last_30 = float(_get(values, "rr_last_30", crr))

    for name, number in (
        ("runs_last_12", runs_last_12), ("runs_last_30", runs_last_30),
        ("rr_last_12", rr_last_12), ("rr_last_30", rr_last_30),
    ):
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be a finite non-negative number")

    team_avg, opp_avg = _historical_defaults(batting_team, opposition)
    team_avg = float(_get(values, "team_hist_avg_score", team_avg))
    opp_avg = float(_get(values, "opp_hist_avg_conceded", opp_avg))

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
        "is_dot": is_dot,
        "is_four": is_four,
        "is_six": is_six,
        "wickets_remaining": wickets_remaining,
        "balls_remaining": balls_remaining,
        "crr": crr,
        "runs_last_12": runs_last_12,
        "runs_last_30": runs_last_30,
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


# Clear alias for callers that prefer the shorter browser-preprocessing name.
build_prediction_row = prepare_prediction_input



