# BashCast

BashCast is an end-to-end Big Bash League first-innings score prediction application. It uses a trained scikit-learn pipeline, a FastAPI service, and a Streamlit interface.

## Features

- Predict a first-innings final score for horizons of 2–10 overs
- Enter match state, batting context, and last-ball events in Streamlit
- Use the same raw fields through the FastAPI `/predict` endpoint
- Notebook-aligned match-state, rolling, and phase feature derivation
- Docker support for deploying the FastAPI service

## Prediction inputs

- Venue
- Batting team
- Opposition team
- 0-based over number
- Ball number within the over
- Current score
- Wickets lost
- Prediction horizon from 2 to 10 overs
- Runs off bat
- Extras runs
- Wicket
- Wide
- No-ball
- Bye
- Leg-bye

Derived model features such as current run rate, remaining balls, rolling runs, rolling run rates, wickets remaining, dot/four/six flags, and phase flags are calculated by `src/preprocessing.py`.

## Local setup

Create and activate the virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the API

```powershell
python -m uvicorn api.main:app --reload
```

API documentation:

```text
http://localhost:8000/docs
```

## Run the Streamlit interface

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, normally:

```text
http://localhost:8501
```

## API endpoints

### Health check

```text
GET /
```

### Metrics

```text
GET /metrics
```

### Prediction

```text
POST /predict
```

Example request:

```json
{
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
  "is_wicket": 0,
  "is_wide": 0,
  "is_noball": 0,
  "is_bye": 0,
  "is_legbye": 0
}
```

## Testing

```powershell
python -m pytest tests/test_bashcast.py -q
```

## Docker

Docker is optional for local container validation. It is not required for Vercel.

Build the API image:

```powershell
docker build -t bashcast-api .
```

Run the API locally:

```powershell
docker run --rm -p 80:80 --env PORT=80 bashcast-api
```

Open `http://localhost:80/docs`.

## Deployment

Deployment instructions are documented in `DEPLOYMENT.md`.

- Primary FastAPI target: Vercel serverless Python deployment.
- Streamlit UI: Streamlit Community Cloud.
- Vercel entry point: `api/index.py` exports the FastAPI application.
- Vercel routing: `vercel.json` sends application routes to `api/index.py`.
- Docker: optional local validation only.
- Render: do not use without an explicit deployment requirement.

Configure `CORS_ORIGINS` with the exact Streamlit UI origin before production use. The current UI loads the model directly, so `BASHCAST_API_URL` is not required yet.

### Live deployment links

- Vercel FastAPI service: add the deployed API URL here
- Streamlit app: add the deployed app URL here

A live screenshot can be added to this README after deployment.

## Project structure

```text
-BashCast/
├── app.py
├── api/
│   ├── main.py
│   └── index.py
├── src/
│   ├── preprocessing.py
│   └── predict.py
├── models/
│   └── best_model.joblib
├── artifacts/
│   └── metrics_summary.json
├── data/
│   ├── processed/
│   └── raw/
├── notebooks/
├── tests/
├── Dockerfile
├── vercel.json
├── DEPLOYMENT.md
└── requirements.txt
```

## Model and evaluation

The notebook workflow uses a Ridge regression pipeline with chronological, leakage-safe train, validation, and test splits. The model uses venue, team, match-state, rolling, and phase features.

Reported held-out test metrics:

| Metric | Result |
|---|---:|
| RMSE | 14.7954 runs |
| MAE | 10.9089 runs |
| R² | 0.9126 |

## Limitations

- Predictions are based on the supplied match state and cannot incorporate live unseen match history.
- Unknown teams or venues may reduce accuracy because the model uses notebook-trained categorical encodings.
- Accuracy generally decreases as the prediction horizon grows.
