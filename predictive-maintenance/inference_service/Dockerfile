# Inference service: legacy REST API + /v2 uncertainty-aware RUL endpoints.
# Build from the repository root so the pdm package and model bundles are in context:
#   docker build -f predictive-maintenance/inference_service/Dockerfile -t pm-inference-api .
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md /opt/pdm/
COPY src /opt/pdm/src
RUN pip install --no-cache-dir "/opt/pdm[serving]"

COPY predictive-maintenance/inference_service/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY predictive-maintenance/shared ./shared
COPY predictive-maintenance/inference_service ./inference_service
COPY models ./models

ENV PDM_BUNDLE=/app/models/FD001
RUN useradd --create-home appuser && mkdir -p /app/cache && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "inference_service.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
