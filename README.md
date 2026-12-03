# BashCast

BashCast is an end-to-end machine-learning application for predicting first-innings BBL cricket scores. It combines a trained scikit-learn pipeline, a FastAPI prediction service, and a Streamlit user interface.

The model supports prediction horizons from 2 to 10 overs and is limited to first-innings match states.

## Live application

- Streamlit UI: add the Streamlit Community Cloud URL here after deployment.
- FastAPI service: add the Render, Google Cloud Run, or Hugging Face Spaces URL here after deployment.
- API documentation: `<API_URL>/docs`

## Screenshot

Add a screenshot of the deployed Streamlit interface at `docs/bashcast-ui.png`, then reference it here:

`![BashCast prediction interface](docs/bashcast-ui.png)`

## Prediction inputs

- Venue
- Batting team
- Opposition team
- 0-based over number
- Ball number within the over
- Current score
- Wickets lost
- Prediction horizon from 2 to 10 overs
- Last-ball runs, extras, wicket, wide, no-ball, bye, and leg-bye fields

## Model and features

The notebook workflow creates strict first-innings, multi-horizon training rows. The winning pipeline is a Ridge regression model with training-only preprocessing:

- One-hot encoding for venue, batting team, and opposition
- Median imputation and standard scaling for numerical features
- Chronological season-based train, validation, and test splits
- Grouped cross-validation by match ID to reduce match leakage
- Targets covering `plus_2` through `plus_10` horizons

The model artifact is stored at `models/best_model.joblib`. Evaluation data and metadata are stored in `artifacts/metrics_summary.json`.

## Evaluation metrics

The notebook-selected Ridge model reports the following held-out test metrics:

| Metric | Test result |
|---|---:|
| RMSE | 14.7954 runs |
| MAE | 10.9089 runs |
| R² | 0.9126 |

Validation RMSE is 13.4782 runs. Metrics vary by prediction horizon and match context; the complete breakdown is available through `GET /metrics` and in `artifacts/metrics_summary.json`.

## Technologies

- Python
- pandas and NumPy
- scikit-learn
- Joblib
- FastAPI and Pydantic
- Streamlit
- PyArrow and Fastparquet
- pytest
- Docker

## Local setup

### 1. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Start the API

```powershell
uvicorn api.main:app --reload
```

The API is available at `http://localhost:8000`, with Swagger documentation at `http://localhost:8000/docs`.

### 3. Start the Streamlit UI

In another terminal:

```powershell
streamlit run app.py
```

Open the URL displayed by Streamlit, normally `http://localhost:8501`.

## API usage

Health check:

```text
GET /
```

Model metrics:

```text
GET /metrics
```

Prediction:

```text
POST /predict
```

Example request body:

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
  "runs_total": 1,
  "is_wicket": 0,
  "is_wide": 0,
  "is_noball": 0,
  "is_bye": 0,
  "is_legbye": 0
}
```

## Run with Docker

Build the FastAPI image:

```powershell
docker build -t bashcast-api .
```

Run the container:

```powershell
docker run --rm -p 8000:8000 bashcast-api
```

Open `http://localhost:8000/docs`.

## Testing

Run the automated prediction and API tests:

```powershell
python -m pytest tests/test_bashcast.py -q
```

## Dataset

The source data is BBL match delivery data in Cricsheet JSON format, stored in `data/raw/bbl_male_json.zip`. The notebooks prepare cleaned and chronological parquet datasets under `data/processed`:

- `bbl_deliveries_cleaned.parquet`
- `bbl_train.parquet`
- `bbl_val.parquet`
- `bbl_test.parquet`

The project is restricted to standard first-innings deliveries. It excludes prohibited chasing and second-innings target fields.

## Project structure

```text
-BashCast/
├── api/
│   └── main.py
├── app.py
├── artifacts/
│   └── metrics_summary.json
├── data/
│   ├── processed/
│   └── raw/
├── models/
│   ├── best_model.joblib
│   └── plots/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   └── predict.py
├── tests/
│   └── test_bashcast.py
├── Dockerfile
└── requirements.txt
```

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new Streamlit Community Cloud app.
3. Set the entry point to `app.py`.
4. Install dependencies from `requirements.txt`.
5. Add the deployed API URL to the Streamlit app configuration when the UI is changed to call a remote API.

### Docker FastAPI service

Deploy the Dockerfile to Render, Google Cloud Run, or Hugging Face Spaces. Ensure the service exposes port `8000` and that the model and processed parquet files remain included in the container.

## Limitations and future improvements

- Predictions use user-provided match state and a best-effort historical fallback, rather than live ball-by-ball match integration.
- Unknown venue or team categories are handled with the notebook's encoder fallback behavior; accuracy may be lower outside observed categories.
- Multi-horizon accuracy decreases as the prediction horizon grows.
- Future work could add live scores, innings outcome confidence intervals, a simulation endpoint, authentication, monitoring, and CI/CD deployment automation.
