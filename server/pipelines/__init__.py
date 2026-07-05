"""Pipeline selection."""
from __future__ import annotations

import logging

from ..config import Settings
from .base import GenerationParams, Pipeline, ProgressFn, VIEW_NAMES  # noqa: F401
from .mock import MockPipeline

logger = logging.getLogger(__name__)


def select_pipeline(settings: Settings) -> "Pipeline":
    """Pick the real Hunyuan3D pipeline or the mock, per settings.mode.

    auto: real if hy3dgen + CUDA are available, otherwise mock (with the
    reason surfaced in /api/health so a broken install is never silent).
    """
    if settings.mode == "mock":
        return MockPipeline(reason="mock mode requested")

    try:
        from .hunyuan import HunyuanPipeline

        return HunyuanPipeline(settings)
    except Exception as e:
        if settings.mode == "real":
            raise
        logger.warning("Falling back to mock pipeline: %s", e)
        return MockPipeline(reason=str(e))
