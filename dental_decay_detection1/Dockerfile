FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=10000 \
    MODEL_PATH=/app/dental_frcnn_hybrid_fc.onnx \
    PRELOAD_MODEL=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY web.py smart_infer.py dental_frcnn_hybrid_fc.onnx ./
COPY templates ./templates
COPY static ./static

EXPOSE 10000

CMD ["python", "web.py"]
