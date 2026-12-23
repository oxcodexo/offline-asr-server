#!/usr/bin/env python3
"""Docker-host verification for supervisor-driven worker lifecycle.

This script runs on the Docker host after the Compose stack is up. It uses the
public gateway API for transcription and the local Docker CLI only to observe
the dynamically managed worker container. It verifies:

1. no worker container for the selected model exists before the request;
2. a transcription request triggers creation and startup of exactly one worker;
3. the worker is running, labelled as managed, has no published host ports,
   and answers its authenticated /health endpoint;
4. the transcription succeeds through the gateway;
5. after the configured idle TTL the supervisor removes the worker container.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GATEWAY_URL = "http://127.0.0.1:8080"
DEFAULT_OPS_URL = "http://127.0.0.1:9090"
DEFAULT_STACK_ID = "stt-server"


class VerificationError(Exception):
    """A verification step failed."""


@dataclass(frozen=True)
class WorkerContainer:
    container_id: str
    name: str
    state: str


def run_docker(args: list[str], *, stdin: str | None = None) -> str:
    result = subprocess.run(
        ["docker", *args],
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise VerificationError(f"docker {' '.join(args[:2])} failed: {detail[:500]}")
    return result.stdout


def list_worker_containers(
    model_id: str,
    stack_id: str,
    *,
    docker_runner: Callable[..., str] = run_docker,
) -> list[WorkerContainer]:
    output = docker_runner(
        [
            "ps",
            "-a",
            "--filter",
            "label=asr.managed=true",
            "--filter",
            f"label=asr.stack={stack_id}",
            "--filter",
            f"label=asr.model-id={model_id}",
            "--format",
            "{{.ID}}\t{{.Names}}\t{{.State}}",
        ]
    )
    containers: list[WorkerContainer] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            raise VerificationError(f"unexpected docker ps output line: {line!r}")
        containers.append(
            WorkerContainer(
                container_id=fields[0],
                name=fields[1],
                state=fields[2],
            )
        )
    return containers


def inspect_container(
    container_id: str,
    *,
    docker_runner: Callable[..., str] = run_docker,
) -> dict[str, Any]:
    output = docker_runner(["inspect", container_id])
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"docker inspect returned invalid JSON: {exc}") from None
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise VerificationError("docker inspect returned an unexpected shape")
    return payload[0]


def inspect_env(inspect_data: dict[str, Any]) -> dict[str, str]:
    config = inspect_data.get("Config")
    if not isinstance(config, dict):
        return {}
    raw_env = config.get("Env")
    if not isinstance(raw_env, list):
        return {}
    result: dict[str, str] = {}
    for item in raw_env:
        if isinstance(item, str) and "=" in item:
            key, value = item.split("=", 1)
            result[key] = value
    return result


def validate_worker_inspect(
    inspect_data: dict[str, Any],
    *,
    model_id: str,
    stack_id: str,
) -> None:
    config = inspect_data.get("Config")
    state = inspect_data.get("State")
    host_config = inspect_data.get("HostConfig")
    network_settings = inspect_data.get("NetworkSettings")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise VerificationError("worker container inspect is missing Config or State")
    labels = config.get("Labels")
    if not isinstance(labels, dict):
        labels = {}
    expected_labels = {
        "asr.managed": "true",
        "asr.stack": stack_id,
        "asr.model-id": model_id,
    }
    for key, expected in expected_labels.items():
        if labels.get(key) != expected:
            raise VerificationError(
                f"worker label {key!r} expected {expected!r}, got {labels.get(key)!r}"
            )
    if state.get("Running") is not True:
        raise VerificationError(
            f"worker container is not running (state={state.get('Status')!r})"
        )
    if isinstance(host_config, dict):
        port_bindings = host_config.get("PortBindings")
        if port_bindings:
            raise VerificationError(
                f"worker must not publish host ports, got {port_bindings!r}"
            )
    if isinstance(network_settings, dict):
        ports = network_settings.get("Ports")
        if isinstance(ports, dict) and any(bool(value) for value in ports.values()):
            raise VerificationError(
                f"worker must not publish host ports, got {ports!r}"
            )


def check_worker_health(
    container_id: str,
    *,
    inspect_data: dict[str, Any],
    docker_runner: Callable[..., str] = run_docker,
) -> dict[str, Any]:
    env = inspect_env(inspect_data)
    token = env.get("ASR_WORKER_INTERNAL_TOKEN")
    if not token:
        raise VerificationError(
            "worker container does not expose ASR_WORKER_INTERNAL_TOKEN for verification"
        )
    port = env.get("ASR_WORKER_PORT", "9002")
    script = (
        "import json, sys, urllib.request; "
        "config = json.load(sys.stdin); "
        "request = urllib.request.Request("
        "f\"http://127.0.0.1:{config['port']}/health\", "
        "headers={'Authorization': 'Bearer ' + config['token']}); "
        "print(urllib.request.urlopen(request, timeout=5).read().decode())"
    )
    output = docker_runner(
        ["exec", "-i", container_id, "python", "-c", script],
        stdin=json.dumps({"token": token, "port": port}),
    )
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"worker /health returned invalid JSON: {exc}") from None
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        raise VerificationError(f"worker /health did not report ok: {payload!r}")
    return payload


def build_multipart(
    audio: Path,
    *,
    model_id: str,
) -> tuple[bytes, str]:
    boundary = f"----asr-verify-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(audio.name)[0] or "application/octet-stream"
    chunks: list[bytes] = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        model_id.encode("utf-8"),
        b"\r\n",
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; filename="{audio.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode(),
        audio.read_bytes(),
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def request_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            status_code = int(response.status)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise VerificationError(
            f"{method} {url} failed with HTTP {exc.code}: {detail[:500]}"
        ) from None
    except urllib.error.URLError as exc:
        raise VerificationError(f"{method} {url} failed: {exc.reason}") from None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"{method} {url} returned non-JSON response: {exc}") from None
    if not isinstance(payload, dict):
        raise VerificationError(f"{method} {url} returned a non-object JSON response")
    return status_code, payload


def transcribe(
    *,
    gateway_url: str,
    api_key: str,
    model_id: str,
    audio: Path,
    timeout: float,
    request_id: str = "docker-stack-verification",
) -> dict[str, Any]:
    body, content_type = build_multipart(audio, model_id=model_id)
    status_code, payload = request_json(
        f"{gateway_url.rstrip('/')}/v1/audio/transcriptions",
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
            "X-Request-ID": request_id,
        },
        data=body,
        timeout=timeout,
    )
    if status_code != 200:
        raise VerificationError(
            f"transcription returned HTTP {status_code}: {payload!r}"
        )
    if not isinstance(payload.get("text"), str):
        raise VerificationError(f"transcription response has no text: {payload!r}")
    return payload


def wait_for_running_worker(
    *,
    model_id: str,
    stack_id: str,
    timeout: float,
    docker_runner: Callable[..., str] = run_docker,
) -> WorkerContainer:
    deadline = time.monotonic() + timeout
    while True:
        containers = list_worker_containers(
            model_id, stack_id, docker_runner=docker_runner
        )
        running = [container for container in containers if container.state == "running"]
        if running:
            if len(running) > 1:
                raise VerificationError(
                    f"expected one running worker for {model_id!r}, found {len(running)}"
                )
            return running[0]
        if time.monotonic() >= deadline:
            raise VerificationError(
                f"no running worker container for {model_id!r} after {timeout:g}s"
            )
        time.sleep(0.5)


def wait_for_idle_removal(
    *,
    model_id: str,
    stack_id: str,
    idle_timeout: float,
    poll_interval: float,
    docker_runner: Callable[..., str] = run_docker,
    on_poll: Callable[[list[WorkerContainer]], None] | None = None,
) -> float:
    started = time.monotonic()
    deadline = started + idle_timeout + max(30.0, poll_interval * 3)
    while True:
        containers = list_worker_containers(
            model_id, stack_id, docker_runner=docker_runner
        )
        if not containers:
            return time.monotonic() - started
        if on_poll is not None:
            on_poll(containers)
        if time.monotonic() >= deadline:
            names = ", ".join(container.name for container in containers)
            raise VerificationError(
                f"worker for {model_id!r} was not removed within idle timeout: {names}"
            )
        time.sleep(poll_interval)


def verify(args: argparse.Namespace) -> dict[str, Any]:
    audio = Path(args.audio)
    if not audio.is_file():
        raise VerificationError(f"audio file does not exist: {audio}")
    gateway_url = args.gateway_url.rstrip("/")
    ops_url = args.ops_url.rstrip("/")
    model_id = str(args.model)
    stack_id = str(args.stack_id)
    docker_runner = run_docker

    initial = list_worker_containers(
        model_id, stack_id, docker_runner=docker_runner
    )
    if initial:
        names = ", ".join(container.name for container in initial)
        raise VerificationError(
            f"worker for {model_id!r} already exists ({names}); use a lazy model that "
            "has not been started, or wait for its idle TTL before verifying"
        )

    status_code, readiness = request_json(
        f"{ops_url}/readyz", timeout=min(args.request_timeout, 10.0)
    )
    if status_code != 200:
        raise VerificationError(f"gateway readiness check failed: {readiness!r}")

    started = time.monotonic()
    result = transcribe(
        gateway_url=gateway_url,
        api_key=args.api_key,
        model_id=model_id,
        audio=audio,
        timeout=args.request_timeout,
    )
    request_seconds = time.monotonic() - started

    container = wait_for_running_worker(
        model_id=model_id,
        stack_id=stack_id,
        timeout=10.0,
        docker_runner=docker_runner,
    )
    inspect_data = inspect_container(
        container.container_id, docker_runner=docker_runner
    )
    validate_worker_inspect(inspect_data, model_id=model_id, stack_id=stack_id)
    health = check_worker_health(
        container.container_id,
        inspect_data=inspect_data,
        docker_runner=docker_runner,
    )

    def report_poll(containers: list[WorkerContainer]) -> None:
        print(
            f"waiting for idle removal: {', '.join(c.name for c in containers)}",
            file=sys.stderr,
        )

    removal_seconds = wait_for_idle_removal(
        model_id=model_id,
        stack_id=stack_id,
        idle_timeout=args.idle_timeout,
        poll_interval=args.poll_interval,
        docker_runner=docker_runner,
        on_poll=report_poll,
    )
    inspect_config = inspect_data.get("Config")
    labels = inspect_config.get("Labels") if isinstance(inspect_config, dict) else None
    worker_id = labels.get("asr.worker-id") if isinstance(labels, dict) else None
    return {
        "status": "ok",
        "model_id": model_id,
        "stack_id": stack_id,
        "worker_container": container.name,
        "worker_id": worker_id,
        "request_seconds": round(request_seconds, 3),
        "health": health,
        "transcription": result,
        "idle_removed": True,
        "removal_seconds": round(removal_seconds, 3),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify request-triggered Docker worker creation, health, "
            "transcription, and idle removal against a running ASR Compose stack."
        )
    )
    parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
    parser.add_argument("--ops-url", default=DEFAULT_OPS_URL)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True, help="Path to a local WAV/audio sample")
    parser.add_argument("--stack-id", default=DEFAULT_STACK_ID)
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=900.0,
        help="Configured idle_ttl_seconds for the model (default: 900).",
    )
    parser.add_argument("--request-timeout", type=float, default=360.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = verify(args)
    except VerificationError as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
