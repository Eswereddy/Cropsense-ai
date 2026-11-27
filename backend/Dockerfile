FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# CPU-only torch keeps the image small (use a CUDA base image + default torch wheels for GPU serving).
COPY requirements.txt .
RUN grep -v -E '^(torch|torchvision)' requirements.txt > /tmp/req.txt \
 && pip install -r /tmp/req.txt \
 && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY ml ./ml
# weights/ and reports/ are mounted as volumes (see docker-compose.yml) so models can be swapped without rebuilding.
RUN mkdir -p weights reports logs

ENV WEIGHTS_DIR=/srv/weights REPORTS_DIR=/srv/reports LOG_DIR=/srv/logs
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
