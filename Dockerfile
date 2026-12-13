# Food-101 classifier service -- FA23-BCS-043
# Build context must contain app/model/model.pt and app/model/metrics.json
# (downloaded from the Kaggle run with `kaggle kernels output`; jenkins/build.sh copies them in).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/srv/app/model

WORKDIR /srv

# CPU-only PyTorch keeps the image ~1 GB instead of ~5 GB with CUDA.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY app/ app/
RUN test -f app/model/model.pt && test -f app/model/metrics.json \
    || (echo "app/model/model.pt and app/model/metrics.json are required" && exit 1)

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
