# Retraining scheduler: weekly drift check -> retrain -> champion/challenger gate.
# Build from the repository root so the pdm package and configs are in context:
#   docker build -f predictive-maintenance/ml_pipeline/Dockerfile -t pm-retrain-scheduler .
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md /opt/pdm/
COPY src /opt/pdm/src
COPY configs /opt/pdm/configs
RUN pip install --no-cache-dir "/opt/pdm[tracking]"

COPY predictive-maintenance/ml_pipeline/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY predictive-maintenance/shared ./shared
COPY predictive-maintenance/ml_pipeline/scheduler.py ./scheduler.py
COPY predictive-maintenance/ml_pipeline/retrain ./retrain

ENV CMAPSS_DIR=/data/CMAPSS
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

CMD ["python", "scheduler.py"]
