"""Application settings.

Everything can be set via environment variables (P23D_*) and overridden by
CLI flags in server.main. Defaults are tuned for an 8 GB consumer GPU
(e.g. RTX 2080): fp16, CPU offload, turbo (step-distilled) shape model.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Shape-model variants of tencent/Hunyuan3D-2mv (multi-view conditioned).
# "turbo" is step-distilled: near-identical geometry in a fraction of the
# steps, which matters a lot when weights are being offloaded to system RAM.
VARIANTS = {
    "turbo": {"subfolder": "hunyuan3d-dit-v2-mv-turbo", "default_steps": 5},
    "fast": {"subfolder": "hunyuan3d-dit-v2-mv-fast", "default_steps": 10},
    "standard": {"subfolder": "hunyuan3d-dit-v2-mv", "default_steps": 30},
}


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


@dataclass
class Settings:
    host: str = os.environ.get("P23D_HOST", "127.0.0.1")
    port: int = int(os.environ.get("P23D_PORT", "8000"))

    # "auto": use the real pipeline if hy3dgen + CUDA are available, else mock.
    # "real": fail hard if the pipeline can't load. "mock": always mock.
    mode: str = os.environ.get("P23D_MODE", "auto")

    # Shape generation (multi-view conditioned model)
    model_path: str = os.environ.get("P23D_MODEL", "tencent/Hunyuan3D-2mv")
    variant: str = os.environ.get("P23D_VARIANT", "turbo")
    device: str = os.environ.get("P23D_DEVICE", "cuda")

    # Texture generation (Hunyuan3D-Paint lives in the base 2.0 repo)
    texgen_model_path: str = os.environ.get("P23D_TEXGEN_MODEL", "tencent/Hunyuan3D-2")
    paint_subfolder: str = os.environ.get(
        "P23D_PAINT_SUBFOLDER", "hunyuan3d-paint-v2-0-turbo"
    )

    # 8 GB VRAM survival kit
    low_vram: bool = field(default_factory=lambda: _env_bool("P23D_LOW_VRAM", True))
    enable_flashvdm: bool = field(
        default_factory=lambda: _env_bool("P23D_FLASHVDM", True)
    )
    # Query points per VAE-decode chunk. Lower = less VRAM, slower decode.
    num_chunks: int = int(os.environ.get("P23D_NUM_CHUNKS", "20000"))
    # Decimation target before texturing — REQUIRED on 8 GB: texture-stage
    # VRAM scales with face count (dense meshes have caused >100 GiB allocs
    # upstream, see Hunyuan3D-2 issue #270).
    max_faces: int = int(os.environ.get("P23D_MAX_FACES", "40000"))

    # Generation defaults (overridable per request)
    default_octree_resolution: int = int(os.environ.get("P23D_OCTREE", "256"))
    default_guidance_scale: float = float(os.environ.get("P23D_GUIDANCE", "5.0"))

    output_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("P23D_OUTPUT_DIR", "outputs"))
    )
    # Where the vendored Hunyuan3D-2 repo lives (added to sys.path if
    # hy3dgen isn't installed in the environment).
    vendor_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("P23D_VENDOR_DIR", "vendor/Hunyuan3D-2")
        )
    )

    @property
    def shape_subfolder(self) -> str:
        return VARIANTS[self.variant]["subfolder"]

    @property
    def default_steps(self) -> int:
        return VARIANTS[self.variant]["default_steps"]
