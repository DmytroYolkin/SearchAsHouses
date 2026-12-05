# Gateway image (#46): the API for BelBazaar; it calls the models and llm-guard services.
#   docker build -t searchashouses-gateway:1 services/gateway        (from searchashouses/)
#   docker run --rm -p 8000:8000 -e MODELS_URL=http://models:8001 -e LLM_GUARD_URL=http://llm-guard:8002 searchashouses-gateway:1
FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/DmytroYolkin/SearchAsHouses"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway ./gateway
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
