# Standalone uncertainty-aware RUL API (no Kafka or database needed).
#   docker build -t pdm-rul-api . && docker run -p 8000:8000 pdm-rul-api
#   open http://localhost:8000/docs
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serving]"

COPY models ./models
ENV PDM_BUNDLE=/app/models/FD001

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "pdm.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
