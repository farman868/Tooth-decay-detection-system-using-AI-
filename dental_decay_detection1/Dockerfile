FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    MODEL_PATH=/app/3.ckpt

WORKDIR /app

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

# Install CPU-only PyTorch & torchvision first for smaller image and fast layer caching
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 torchvision==0.20.1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user:user web.py smart_infer.py 3.ckpt ./
COPY --chown=user:user templates ./templates
COPY --chown=user:user static ./static

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health')" || exit 1

CMD ["python", "web.py"]
