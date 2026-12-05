# Models service image (#39): FastAPI + the registered searchashouses-bundle, CPU only.
# Before building, download the bundle (git-ignored):
#   python services/models/fetch_bundle.py --version 2        (from searchashouses/)
#   docker build -t searchashouses-models:2 services/models
#   docker run --rm -p 8001:8001 searchashouses-models:2
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app
# Packages first: this layer is rebuilt only when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The bundle first (it changes rarely), then the code: a code change does not copy 1 GB again.
COPY bundle /bundle
COPY models_service ./models_service
ENV BUNDLE_PATH=/bundle

# A non-root user: the service only reads the bundle.
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8001
# BUNDLE_VERSION comes from the downloaded bundle, so the image always reports what it holds.
CMD ["sh", "-c", "BUNDLE_VERSION=$(cat /bundle/BUNDLE_VERSION.txt) exec uvicorn models_service.main:app --host 0.0.0.0 --port 8001"]
