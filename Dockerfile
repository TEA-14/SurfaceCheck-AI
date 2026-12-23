FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY backend/runtime.txt ./runtime.txt
RUN pip install --no-cache-dir --only-binary=:all: -r runtime.txt
COPY backend/main.py backend/inference.py backend/
COPY ml/src/features.py ml/src/preprocessing.py ml/src/
COPY ml/artifacts/model.joblib ml/artifacts/metrics.json ml/artifacts/model_info.json ml/artifacts/
USER 10001:10001
RUN python -c "from backend.inference import Model; Model()"
EXPOSE 10000
CMD ["sh","-c","exec python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --limit-concurrency 8"]
