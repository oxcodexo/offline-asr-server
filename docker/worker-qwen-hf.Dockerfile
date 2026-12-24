# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_DATASETS_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ASR_WORKER_HOST=0.0.0.0 \
    ASR_WORKER_PORT=9002

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA 13.x PyTorch wheels are self-contained; the host NVIDIA driver is injected
# at runtime by the NVIDIA Container Toolkit. vLLM is intentionally never installed.
COPY docker/lockfiles/worker-qwen-hf.txt /tmp/constraints.txt
RUN python -m pip install --no-cache-dir --upgrade -c /tmp/constraints.txt \
        "pip==26.3.1" "setuptools==84.2.1" "wheel==0.48.0" \
    && python -m pip install --no-cache-dir -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        "torch==2.9.1+cu130" \
    && python -m pip install --no-cache-dir -c /tmp/constraints.txt \
        "qwen-asr==0.0.6" \
        "transformers==4.57.6" \
        "fastapi==0.168.4" \
        "pydantic==2.14.4" \
        "uvicorn[standard]==0.58.0" \
        "numpy>=1.26,<3.0"

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

RUN python -c "from importlib.metadata import version; from importlib.util import find_spec; \
    assert version('qwen-asr') == '0.0.6'; \
    assert version('transformers') == '4.57.6'; \
    assert version('torch') == '2.9.1+cu130'; \
    assert version('fastapi') == '0.168.4'; \
    assert version('pydantic') == '2.14.4'; \
    assert version('uvicorn') == '0.58.0'; \
    assert find_spec('vllm') is None; \
    import qwen_asr; \
    import asr_worker_qwen_hf.app"

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin worker \
    && mkdir -p /models /var/lib/asr \
    && chown worker:worker /models /var/lib/asr

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import os, urllib.request; req = urllib.request.Request('http://127.0.0.1:9002/health', headers={'Authorization': 'Bearer ' + os.environ.get('ASR_WORKER_INTERNAL_TOKEN', '')}); urllib.request.urlopen(req, timeout=2)"

USER worker
EXPOSE 9002
CMD ["asr-worker-qwen-hf"]
