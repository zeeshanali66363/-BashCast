import sys
import json
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from src.preprocessing import prepare_prediction_input

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics_summary.json"
SUPPORTED_HORIZONS = tuple(range(2, 11))

_MODEL: Any | None = None
_MODEL_LOCK = Lock()


def load_model():
    """Load the complete notebook-trained pipeline once per process."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                if not MODEL_PATH.exists():
                    raise FileNotFoundError(f"Missing trained model: {MODEL_PATH}")
                _MODEL = joblib.load(MODEL_PATH)
    return _MODEL


def predict_first_innings(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an input state and return a first-innings predicted score."""
    horizon = int(values.get("horizon_overs", values.get("horizon", 2)))
    over = int(values.get("over", 0))
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError("horizon_overs must be between 2 and 10")

    remaining = 20 - over - 1   # exclude the current over, which is in progress
    if remaining < 2:
        raise ValueError("At least 2 overs must remain in the first innings")

    effective_horizon = min(horizon, remaining)
    row = prepare_prediction_input({**values, "horizon_overs": effective_horizon})
    raw_prediction = float(load_model().predict(row)[0])
    current_score = int(row["current_score"].iloc[0])
    predicted_score = max(int(round(raw_prediction)), current_score)

    return {
        "predicted_score": predicted_score,
        "horizon_overs": effective_horizon,
        "horizon_type": f"plus_{effective_horizon}",
        "current_score": current_score,
    }


def get_metrics() -> dict[str, Any]:
    """Load the notebook-produced metrics summary."""
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)