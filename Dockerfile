FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
RUN useradd --system --uid 10001 appuser
COPY bridge_api ./bridge_api
COPY src/bridge_features.py ./src/bridge_features.py
COPY results/models/logistic.joblib ./results/models/logistic.joblib
USER appuser
CMD ["sh", "-c", "exec python -m uvicorn bridge_api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
