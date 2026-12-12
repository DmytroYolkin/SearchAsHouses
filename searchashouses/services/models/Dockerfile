# Models service base image (#39, #48): FastAPI + CPU torch + the code, WITHOUT a bundle.
# CI builds this one and pushes it to GHCR (images.yml). Dockerfile.bundle adds a bundle on top.
# The context is searchashouses/ (#66): the index refresh reuses the pipeline's cleaning code.
#   docker build -f services/models/Dockerfile -t searchashouses-models-base:local .   (from searchashouses/)
FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/DmytroYolkin/SearchAsHouses"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    BUNDLE_PATH=/bundle

WORKDIR /app
# Packages first: this layer is rebuilt only when requirements.txt changes.
COPY services/models/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/models/models_service ./models_service
# validate_alerts, build_pairs and build_index code for models_service/refresh.py (#66): new
# alerts get exactly the cleaning, text and references of the training pipeline.
# train_reranker's model and feature code for the re-ranker in /candidates (#70): serving scores
# exactly like training. The re-ranker weights come from the bundle (reranker/), not the internet.
COPY azureml/components/validate_alerts/src/validate_alerts.py \
     azureml/components/build_pairs/src/build_pairs.py \
     azureml/components/build_index/src/build_index.py \
     azureml/components/train_reranker/src/reranker_model.py \
     azureml/components/train_reranker/src/reranker_features.py ./components/

# A non-root user: the service only reads the bundle.
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8001
# BUNDLE_VERSION comes from the bundle (added by Dockerfile.bundle), so the image reports what it holds.
CMD ["sh", "-c", "BUNDLE_VERSION=$(cat /bundle/BUNDLE_VERSION.txt) exec uvicorn models_service.main:app --host 0.0.0.0 --port 8001"]
