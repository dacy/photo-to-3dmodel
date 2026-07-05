"""Mock pipeline: exercises the whole app (upload -> job -> progress -> GLB)
without a GPU or any AI dependencies. Produces a placeholder mesh whose
vertex colors are sampled from the front photo, so you can visually confirm
that inputs flow end-to-end.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import trimesh
from PIL import Image

from .base import GenerationParams, ProgressFn


class MockPipeline:
    name = "mock"
    description = "Placeholder generator (no GPU) — for testing the app flow only"

    def __init__(self, reason: str = ""):
        # Why the mock was chosen (surfaced in /api/health).
        self.reason = reason

    def generate(
        self,
        views: Dict[str, Image.Image],
        params: GenerationParams,
        out_dir: Path,
        report: ProgressFn,
    ) -> Path:
        report("preprocess", 0.1, "Mock: pretending to remove backgrounds")
        for name, img in views.items():
            img.save(out_dir / f"input_{name}.png")
        time.sleep(0.3)

        for i in range(params.steps):
            frac = 0.15 + 0.5 * (i + 1) / params.steps
            report("shape", frac, f"Mock: diffusion step {i + 1}/{params.steps}")
            time.sleep(0.15)

        report("postprocess", 0.7, "Mock: building placeholder mesh")
        # A lumpy sphere deformed by deterministic noise, tinted with colors
        # sampled from the front image.
        rng = np.random.default_rng(params.seed)
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        noise = rng.normal(0.0, 0.06, size=len(mesh.vertices))
        mesh.vertices += mesh.vertex_normals * noise[:, None]

        front = views["front"].convert("RGB").resize((64, 64))
        pixels = np.asarray(front, dtype=np.float64) / 255.0
        # Map vertex position (x, y) into image space for a rough color wash.
        v = mesh.vertices
        u = ((v[:, 0] - v[:, 0].min()) / (np.ptp(v[:, 0]) + 1e-9) * 63).astype(int)
        w = ((v[:, 1].max() - v[:, 1]) / (np.ptp(v[:, 1]) + 1e-9) * 63).astype(int)
        colors = (pixels[w, u] * 255).astype(np.uint8)
        mesh.visual.vertex_colors = np.hstack(
            [colors, np.full((len(colors), 1), 255, dtype=np.uint8)]
        )

        if params.texture:
            report("texture", 0.85, "Mock: pretending to paint texture")
            time.sleep(0.3)

        report("export", 0.95, "Mock: exporting GLB")
        final_path = out_dir / "model.glb"
        mesh.export(str(final_path))
        return final_path
