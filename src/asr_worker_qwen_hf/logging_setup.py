"""Structured JSON logging for the qwen-hf worker."""

from __future__ import annotations

from asr_logging import EXTRA_FIELDS, JsonFormatter, configure_logging

__all__ = ["EXTRA_FIELDS", "JsonFormatter", "configure_logging"]
