# Deployment Guide (Local, Docker & Render Blueprint)

> **Important Disclosure:** Docker container builds and live remote Render cloud deployments were **not executed live** during this offline submission session; all deployment manifests (`render.yaml`, `docker-compose.yml`, `backend/Dockerfile.serve`) were statically audited alongside local `:8000`/`:5173` server connectivity tests.

## 1. Docker Compose (Local Container Deployment)
`docker-compose.yml` defines two services:
- `backend` (`./backend`, port `8000`, mounts `./backend/weights`, `./backend/reports`, `./backend/logs`)
- `frontend` (`./frontend`, Nginx static build exposed on port `8080`, depends on `backend`)
Run:
```bash
docker compose up --build
```

## 2. Render Free-Tier Blueprint (`render.yaml`)
- **`cropsense-xai-api` (Web Service, Docker `backend/Dockerfile.serve`):**
  - Uses torch-free `requirements-serve.txt` (`~300–400 MB` RAM profile fitting Render 512 MB free tier).
  - Health check: `/api/health`.
  - `TRUST_PROXY="1"`, auto-generated `AUTH_SECRET` and `ADMIN_TOKEN`, `CORS_ORIGINS` (`sync: false`, set after static site creation to avoid circular `fromService` lock), and `DATABASE_URL` (`sync: false` for durable Postgres persistence across Render restarts).
- **`cropsense-xai-web` (Static Site, `frontend/dist`):**
  - Build command: `npm install && npm run build`.
  - Connects to API via `VITE_API_URL` referencing `cropsense-xai-api` host (`fromService`), with SPA rewrite `/* -> /index.html`.
