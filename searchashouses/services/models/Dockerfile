# Models service base image (#39, #48): FastAPI + CPU torch + the code, WITHOUT a bundle.
# CI builds this one and pushes it to GHCR (images.yml). Dockerfile.bundle adds a bundle on top.
#   docker build -t searchashouses-models-base:local services/models        (from searchashouses/)
FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/DmytroYolkin/SearchAsHouses"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    BUNDLE_PATH=/bundle

WORKDIR /app
# Packages first: this layer is rebuilt only when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY models_service ./models_service

# A non-root user: the service only reads the bundle.
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8001
# BUNDLE_VERSION comes from the bundle (added by Dockerfile.bundle), so the image reports what it holds.
CMD ["sh", "-c", "BUNDLE_VERSION=$(cat /bundle/BUNDLE_VERSION.txt) exec uvicorn models_service.main:app --host 0.0.0.0 --port 8001"]
