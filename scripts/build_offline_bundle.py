#!/usr/bin/env python3
"""Build the pinned production images and assemble the offline deployment bundle."""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info < (3, 12):  # noqa: UP036 - portable bundle script may run on host Python
    sys.exit(
        f"error: {Path(__file__).name} requires Python 3.12+ (for tomllib); "
        f"found {sys.version_info.major}.{sys.version_info.minor}"
    )


sys.dont_write_bytecode = True  # keep the extracted bundle free of __pycache__


def _bootstrap_repo() -> Path:
    root = Path(__file__).resolve().parent.parent
    for candidate in (root / "lib", root / "src"):
        if (candidate / "asr_deploy").is_dir():
            sys.path.insert(0, str(candidate))
            return root
    sys.exit("error: asr_deploy library not found next to this script")


def main() -> int:
    root = _bootstrap_repo()
    from asr_deploy.bundle import build_offline_bundle_main

    return build_offline_bundle_main(repo_root=root)


if __name__ == "__main__":
    raise SystemExit(main())
