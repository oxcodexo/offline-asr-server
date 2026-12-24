# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DO_NOT_TRACK=1

COPY docker/lockfiles/supervisor.txt /tmp/constraints.txt
RUN python -m pip install --no-cache-dir --upgrade -c /tmp/constraints.txt \
        "pip==26.3.1" "setuptools==84.2.1" "wheel==0.48.0" \
    && python -m pip install --no-cache-dir -c /tmp/constraints.txt \
        "fastapi==0.168.4" \
        "pydantic==2.14.4" \
        "uvicorn[standard]==0.58.0" \
        "httpx==0.29.0"

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

# Import the control-plane entry point without loading gateway VAD/CUDA-less
# inference dependencies; the supervisor only needs FastAPI, Pydantic, Uvicorn,
# HTTPX, and the shared manifest/contract/logging modules.
RUN python -c "from asr_supervisor.main import main; from asr_supervisor.app import create_supervisor_app; assert main and create_supervisor_app"

# The Docker Engine socket is normally owned by root:docker with a host-specific
# GID. The supervisor stays root inside its container so it can use the mounted
# socket; only this service receives the socket (never the gateway or workers).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9100/healthz', timeout=2)"

EXPOSE 9100
CMD ["asr-supervisor", "--config", "/etc/asr/supervisor.toml", "--secrets", "/run/secrets/asr-secrets.toml"]
