"""A stand-in for ``decord`` (LAVIS imports it; video decoding is unused)."""

from __future__ import annotations

from typing import Any

__all__ = ["VideoReader", "bridge"]


class _Bridge:
    """Stand-in for ``decord.bridge``; only ``set_bridge`` is imported."""

    def set_bridge(self, name: str) -> None:
        """Accept the call lavis makes at import time and do nothing with it."""


bridge = _Bridge()


class VideoReader:
    """Refuses to decode: nothing in this project reads a video."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "this project installs a decord stand-in to make `import lavis` "
            "succeeds; no video decoder is available behind it"
        )
