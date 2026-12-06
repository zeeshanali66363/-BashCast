# BashCast Deployment Guide

The primary deployment target for the FastAPI service is Vercel.

## Vercel FastAPI deployment

Vercel serverless deployment requires an ASGI entry point and a Vercel configuration file.

Files used for Vercel:

- `api/index.py` exports the FastAPI application.
- `vercel.json` rewrites application routes to `api/index.py`.
- `requirements.txt` contains the Python dependencies.

Deployment steps:

1. Push the repository to GitHub.
2. Import the repository in the Vercel dashboard.
3. Keep the framework preset as **Other**.
4. Deploy the project without changing the root directory.
5. Add this environment variable if the Streamlit app calls the API:

```text
CORS_ORIGINS=https://your-streamlit-app.streamlit.app
```

6. Redeploy after changing environment variables.

Public endpoints:

- `GET /`
- `GET /metrics`
- `POST /predict`
- `/docs`

The public API URL will look similar to:

```text
https://your-project.vercel.app
```

## Streamlit deployment

Streamlit Community Cloud can host `app.py` separately:

1. Create a Streamlit Community Cloud app.
2. Select the repository and set `app.py` as the main file.
3. Keep the dependencies in `requirements.txt`.
4. Add `BASHCAST_API_URL` only if `app.py` is changed to call the deployed FastAPI service.

The current UI loads the trained model directly, so it does not require the API URL.

## Local API validation

```powershell
python -m uvicorn api.main:app --reload
```

Open `http://localhost:8000/docs`.

## Docker validation

Docker is only needed for local container testing or a future Docker-based host. It is not required for Vercel.

```powershell
docker build -t bashcast-api .
docker run --rm -p 80:80 --env PORT=80 bashcast-api
```

Open `http://localhost:80/docs`.

## Remove unnecessary provider files

`render.yaml` belongs to Render and is not needed for Vercel. Remove it if no other part of the project uses Render:

```powershell
Remove-Item render.yaml
```

Keep `Dockerfile` for optional local container testing. It should not be used as Vercel deployment configuration.
