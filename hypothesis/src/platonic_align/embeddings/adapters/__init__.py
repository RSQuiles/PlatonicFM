"""Model adapters. Each module imports its heavy dependencies lazily inside ``extract``."""

from .base import Adapter, ExtractionResult, get_adapter, register

__all__ = ["Adapter", "ExtractionResult", "get_adapter", "register"]
