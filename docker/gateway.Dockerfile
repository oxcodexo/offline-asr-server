# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DO_NOT_TRACK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir \
        "fastapi==0.168.4" \
        "pydantic==2.14.4" \
        "uvicorn[standard]==0.58.0" \
        "httpx==0.29.0" \
        "numpy==2.5.5" \
        "onnxruntime==1.32.0" \
        "python-multipart==0.0.37"

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir --no-deps .

RUN python -c "from importlib.metadata import version; \
    assert version('fastapi') == '0.168.4'; \
    assert version('pydantic') == '2.14.4'; \
    assert version('uvicorn') == '0.58.0'; \
    assert version('httpx') == '0.29.0'; \
    assert version('onnxruntime') == '1.32.0'; \
    from asr_gateway.app import create_app; \
    assert create_app"

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin gateway \
    && mkdir -p /models /var/lib/asr \
    && chown gateway:gateway /var/lib/asr

USER gateway
EXPOSE 8080 9090
CMD ["asr-gateway", "--config", "/etc/asr/gateway.toml", "--secrets", "/run/secrets/asr-secrets.toml", "--ops-host", "0.0.0.0", "--ops-port", "9090"]
