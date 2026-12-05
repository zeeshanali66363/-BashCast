# BashCast Deployment Guide

The repository is ready to deploy without committing credentials or provider-specific secrets.

## Streamlit Community Cloud

1. Create a Streamlit Community Cloud app.
2. Select the repository and set the main file to `app.py`.
3. Set the Python version to 3.13 if the provider allows it.
4. Ensure `streamlit`, `joblib`, `pandas`, `numpy`, `scikit-learn`, `pyarrow`, and `fastparquet` are installed from `requirements.txt`.
5. Add the deployed API URL as `BASHCAST_API_URL` only if the UI is changed to proxy predictions through the API.

The current UI loads the same trained model directly, so it does not require an API URL to operate.

## Render Docker service

A `render.yaml` blueprint is included:

1. Import the repository into Render.
2. Apply the blueprint or create a Web Service from the Dockerfile.
3. Use port `8000` and health check `/`.
4. Set `CORS_ORIGINS` to the Streamlit app origin for a browser-facing deployment.

Example:

```text
CORS_ORIGINS=https://your-app.streamlit.app
```

## Local container validation

```powershell
docker build -t bashcast-api .
docker run --rm -p 8000:8000 --env PORT=8000 bashcast-api
```

Open `http://localhost:8000/docs` and verify:

- `GET /` returns service status.
- `GET /metrics` returns model metrics.
- `POST /predict` accepts the example payload.
