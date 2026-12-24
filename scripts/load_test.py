#!/usr/bin/env python3
"""Run sync/async load checks through the public gateway API."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info < (3, 12):  # noqa: UP036 - portable bundle script may run on host Python
    sys.exit(
        f"error: {Path(__file__).name} requires Python 3.12+; "
        f"found {sys.version_info.major}.{sys.version_info.minor}"
    )


sys.dont_write_bytecode = True  # keep the extracted bundle free of __pycache__


def _bootstrap_bundle() -> Path:
    root = Path(__file__).resolve().parent.parent
    for candidate in (root / "lib", root / "src"):
        if (candidate / "asr_deploy").is_dir():
            sys.path.insert(0, str(candidate))
            return root
    sys.exit(
        "error: bundle library directory lib/ (or repository src/) is missing; "
        "restore the offline bundle or run scripts/verify_bundle.py"
    )


def main() -> int:
    bundle_root = _bootstrap_bundle()
    from asr_deploy.loadtest import loadtest_main

    return loadtest_main(default_fixtures_dir=bundle_root / "fixtures" / "audio")


if __name__ == "__main__":
    raise SystemExit(main())
