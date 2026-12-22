"""ASR gateway package (lazy entry point to keep imports lightweight)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from asr_gateway.app import create_app


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from asr_gateway.app import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["create_app"]
