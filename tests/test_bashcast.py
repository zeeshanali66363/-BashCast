import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from api.main import app
from src.predict import predict_first_innings
from src.preprocessing import prepare_prediction_input

client = TestClient(app)

VALID_INPUT = {
    "venue": "Sydney Cricket Ground",
    "batting_team": "Sydney Sixers",
    "opposition": "Brisbane Heat",
    "over": 8,
    "ball": 6,
    "current_score": 82,
    "wickets_lost": 3,
    "horizon_overs": 5,
    "runs_batter": 1,
    "runs_extras": 0,
    "runs_last_12": 24,
    "runs_last_30": 48,
}


def test_prediction_helper():
    result = predict_first_innings(VALID_INPUT)
    assert result["predicted_score"] >= result["current_score"]
    assert 2 <= result["horizon_overs"] <= 10


def test_api_predict_endpoint():
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_score"] >= body["current_score"]


def test_api_rejects_invalid_horizon():
    response = client.post("/predict", json={**VALID_INPUT, "horizon_overs": 11})
    assert response.status_code == 422


def test_health_and_metrics():
    assert client.get("/").status_code == 200
    assert client.get("/metrics").status_code == 200


def test_preprocessing_derived_features():
    regular = prepare_prediction_input(VALID_INPUT).iloc[0]
    assert regular["legal_balls_bowled"] == 54
    assert regular["is_powerplay"] == 0
    assert regular["runs_last_12"] == 24
    assert regular["runs_last_30"] == 48
    assert regular["rr_last_12"] == 12.0
    assert regular["rr_last_30"] == 9.6

    wide = prepare_prediction_input({**VALID_INPUT, "is_wide": 1}).iloc[0]
    assert wide["legal_balls_bowled"] == 53
