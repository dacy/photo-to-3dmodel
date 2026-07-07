"""Shared types for generation pipelines."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Protocol

from PIL import Image

# Views the shape model understands, in canonical order. "front" is
# mandatory: the mv model conditions its texture reference and canonical
# orientation on it.
VIEW_NAMES = ("front", "back", "left", "right")

# report(stage, progress 0..1, human-readable message)
# The special stage "warning" records a persistent, non-fatal problem on the
# job (e.g. texture painting failed and the untextured mesh was exported)
# instead of updating stage/progress.
ProgressFn = Callable[[str, float, str], None]


@dataclass
class GenerationParams:
    steps: int
    octree_resolution: int
    guidance_scale: float
    seed: int
    texture: bool = False
    remove_background: bool = True


class Pipeline(Protocol):
    name: str
    description: str

    def generate(
        self,
        views: Dict[str, Image.Image],
        params: GenerationParams,
        out_dir: Path,
        report: ProgressFn,
    ) -> Path:
        """Generate a 3D model from view photos. Returns path to the GLB."""
        ...
