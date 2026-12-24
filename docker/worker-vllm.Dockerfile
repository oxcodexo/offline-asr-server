# syntax=docker/dockerfile:1.7
# Pinned vLLM v0.35.0 release image (CUDA 13.2, Python 3.14).
FROM vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_DATASETS_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ASR_WORKER_HOST=0.0.0.0 \
    ASR_WORKER_PORT=9002

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

# The base image targets Python 3.14 while the repository toolchain pins
# Python 3.12; the worker package is pure Python over already-installed vLLM,
# FastAPI, Pydantic, Uvicorn, HTTPX, NumPy and multipart dependencies.
COPY docker/lockfiles/worker-vllm.txt /tmp/constraints.txt
RUN python3 -m pip install --no-cache-dir --upgrade -c /tmp/constraints.txt \
        "mistral-common[audio]==1.13.1" \
    && python3 -m pip install --no-cache-dir --no-deps \
        --ignore-requires-python . \
    && python3 -c "from importlib.metadata import version; from asr_worker_vllm.config import WorkerConfig; \
        assert version('vllm').startswith('0.35.0'); \
        assert version('mistral-common') == '1.13.1'; \
        import asr_worker_vllm.app; \
        import asr_worker_vllm.main"

RUN mkdir -p /models /var/lib/asr \
    && chown vllm:0 /models /var/lib/asr

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python3 -c "import os, urllib.request; req = urllib.request.Request('http://127.0.0.1:9002/health', headers={'Authorization': 'Bearer ' + os.environ.get('ASR_WORKER_INTERNAL_TOKEN', '')}); urllib.request.urlopen(req, timeout=2)"

USER vllm
EXPOSE 9002
ENTRYPOINT ["asr-worker-vllm"]
