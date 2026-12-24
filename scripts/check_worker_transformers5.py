#!/usr/bin/env python3
"""Real-GPU offline acceptance check for a running worker-transformers5 container."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:9002"


def _request_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            if not isinstance(body, dict):
                raise SystemExit(f"{method} {url} returned a non-object JSON response")
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(
            f"{method} {url} failed with HTTP {exc.code}: {detail[:500]}"
        ) from None
    except urllib.error.URLError as exc:
        raise SystemExit(f"{method} {url} failed: {exc.reason}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Exercise a running worker-transformers5 container with a local snapshot "
            "and normalized 16 kHz mono WAV chunk, fully offline."
        )
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--token", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--chunk-path", required=True)
    parser.add_argument("--chunk-id", default="chunk-000")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--language", default=None)
    parser.add_argument("--adapter-options", default="{}")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=120.0,
        help="How long to poll /health while the worker cold-starts (default: 120).",
    )
    args = parser.parse_args(argv)

    try:
        adapter_options = json.loads(args.adapter_options)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--adapter-options must be valid JSON: {exc}") from None
    if not isinstance(adapter_options, dict):
        raise SystemExit("--adapter-options must be a JSON object")
    base_url = args.base_url.rstrip("/")

    wait_deadline = time.monotonic() + max(args.wait_seconds, 0.0)
    while True:
        try:
            _, health = _request_json(
                f"{base_url}/health",
                token=args.token,
                timeout=min(args.timeout, 10.0),
            )
            break
        except SystemExit:
            if time.monotonic() >= wait_deadline:
                raise
            time.sleep(2.0)
    if health.get("status") != "ok":
        raise SystemExit(f"unexpected health response: {health}")

    _, capabilities = _request_json(
        f"{base_url}/capabilities",
        token=args.token,
        timeout=args.timeout,
    )
    if capabilities.get("worker") != "transformers5":
        raise SystemExit(f"unexpected worker capabilities: {capabilities}")

    request_id = "worker-transformers5-acceptance"
    payload: dict[str, Any] = {
        "request_id": request_id,
        "model": {"id": args.model_id, "path": args.model_path},
        "chunks": [
            {
                "id": args.chunk_id,
                "path": args.chunk_path,
                "start": args.start,
                "end": args.end,
            }
        ],
        "options": {
            "language": args.language,
            "adapter_options": adapter_options,
        },
    }
    _, result = _request_json(
        f"{base_url}/transcribe",
        token=args.token,
        method="POST",
        payload=payload,
        timeout=args.timeout,
    )
    expected_ids = [args.chunk_id]
    actual_ids = [
        chunk.get("id") for chunk in result.get("chunks", []) if isinstance(chunk, dict)
    ]
    if (
        result.get("request_id") != request_id
        or result.get("model_id") != args.model_id
        or actual_ids != expected_ids
    ):
        raise SystemExit(f"unexpected transcribe response: {result}")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
