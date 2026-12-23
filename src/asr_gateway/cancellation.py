"""Cooperative cancellation helpers for blocking job work."""

from __future__ import annotations

import asyncio
from collections.abc import Callable


def raise_if_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise asyncio.CancelledError()


__all__ = ["raise_if_cancelled"]
