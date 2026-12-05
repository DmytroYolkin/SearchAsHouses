# llm-guard image (#45): FastAPI + guardrails G1, G2, G4, G5, G7. CPU only.
#   docker build -t searchashouses-llm-guard:1 services/llm_guard      (from searchashouses/)
#   docker run --rm -p 8002:8002 -e AZURE_OPENAI_ENDPOINT -e AZURE_OPENAI_API_KEY \
#     -e AZURE_OPENAI_DEPLOYMENT searchashouses-llm-guard:1
# Without the AZURE_OPENAI_* variables (or with LLM_ENABLED=false) every note is the template.
FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/DmytroYolkin/SearchAsHouses"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The injection classifier (G2) is downloaded at build time, pinned, so the container never
# downloads anything at start and can run offline.
RUN python -c "from transformers import pipeline; pipeline('text-classification', \
    model='protectai/deberta-v3-base-prompt-injection-v2', \
    revision='90c9989b1a342275dd0d1a95aad283c04e075671')"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY llm_guard ./llm_guard
RUN useradd --create-home --uid 10001 app && chown -R app /app /models
USER app

EXPOSE 8002
CMD ["uvicorn", "llm_guard.main:app", "--host", "0.0.0.0", "--port", "8002"]
