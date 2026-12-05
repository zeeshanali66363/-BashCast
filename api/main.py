import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predict import get_metrics, predict_first_innings

app = FastAPI(title="BashCast BBL Score Predictor", version="1.0.0")

cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    venue: str = Field(min_length=1)
    batting_team: str = Field(min_length=1)
    opposition: str = Field(min_length=1)
    over: int = Field(ge=0, le=19)
    ball: int = Field(default=1, ge=1, le=6)
    current_score: int = Field(ge=0, le=350)
    wickets_lost: int = Field(default=0, ge=0, le=10)
    horizon_overs: int = Field(default=2, ge=2, le=10)
    runs_batter: int = Field(default=0, ge=0, le=6)
    runs_extras: int = Field(default=0, ge=0, le=6)
    runs_last_12: int = Field(default=0, ge=0, le=500)
    runs_last_30: int = Field(default=0, ge=0, le=500)
    is_wicket: int = Field(default=0, ge=0, le=1)
    is_wide: int = Field(default=0, ge=0, le=1)
    is_noball: int = Field(default=0, ge=0, le=1)
    is_bye: int = Field(default=0, ge=0, le=1)
    is_legbye: int = Field(default=0, ge=0, le=1)


class PredictionResponse(BaseModel):
    predicted_score: int
    horizon_overs: int
    horizon_type: str
    current_score: int


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "BashCast"}


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return get_metrics()


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        result = predict_first_innings(request.model_dump())
        return PredictionResponse(**result)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
