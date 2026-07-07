"""Real generation pipeline: Tencent Hunyuan3D-2mv (multi-view conditioned).

Tuned for 8 GB consumer GPUs (RTX 2080 class / Turing):
  * fp16 everywhere — Turing (sm_75) has no bf16, and the upstream pipeline
    defaults to float16 with plain PyTorch SDPA attention (no flash-attn),
    so nothing here requires Ampere+.
  * enable_model_cpu_offload() keeps only the active submodule on the GPU.
  * FlashVDM turbo VAE decode + step-distilled DiT keep runs short.
  * The mesh is decimated before texturing — texture-stage VRAM scales with
    face count and un-decimated meshes OOM even on much larger cards.

The texture stage additionally needs two compiled CUDA/C++ extensions from
the vendored repo (custom_rasterizer, differentiable_renderer). Shape
generation needs no compiled extensions at all. If texturing is requested
but unavailable, we fall back to exporting the untextured mesh and say so.
"""
from __future__ import annotations

import gc
import logging
import sys
from pathlib import Path
from typing import Dict

from PIL import Image

from ..config import Settings
from .base import GenerationParams, ProgressFn

logger = logging.getLogger(__name__)


def ensure_hy3dgen_importable(vendor_dir: Path) -> None:
    """Make the vendored Hunyuan3D-2 repo importable if hy3dgen isn't installed."""
    try:
        import hy3dgen  # noqa: F401
        return
    except ImportError:
        pass
    vendor = vendor_dir.resolve()
    if (vendor / "hy3dgen").is_dir():
        sys.path.insert(0, str(vendor))
        import hy3dgen  # noqa: F401
        return
    raise RuntimeError(
        f"hy3dgen not importable and vendored repo not found at {vendor}. "
        "Run setup.sh / setup.bat first."
    )


def normalize_material_for_viewers(mesh) -> None:
    """Make the painted texture actually visible in PBR viewers.

    hy3dgen returns the textured mesh with a wavefront-style SimpleMaterial.
    When trimesh converts that to glTF, two defaults conspire to render the
    baked texture as near-black in <model-viewer> and other PBR renderers:
    metallicFactor is left unset (the glTF spec defaults it to 1.0 — full
    metal), and SimpleMaterial's default 40%-grey diffuse becomes a
    baseColorFactor that multiplies the texture. Pin a matte, non-metallic,
    untinted material instead.
    """
    from trimesh.visual.material import PBRMaterial, SimpleMaterial

    visual = getattr(mesh, "visual", None)
    material = getattr(visual, "material", None)
    if material is None:
        return
    if isinstance(material, SimpleMaterial):
        material = material.to_pbr()
        visual.material = material
    if isinstance(material, PBRMaterial):
        material.metallicFactor = 0.0
        material.roughnessFactor = 1.0
        if material.baseColorTexture is not None:
            material.baseColorFactor = [255, 255, 255, 255]


class HunyuanPipeline:
    name = "hunyuan3d-2mv"
    description = "Tencent Hunyuan3D-2mv (multi-view conditioned, fp16, low-VRAM)"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._shape_pipeline = None
        self._paint_pipeline = None
        self._rembg = None
        self._texture_error: str | None = None
        ensure_hy3dgen_importable(settings.vendor_dir)
        # Fail fast on missing CUDA rather than mid-job.
        import torch

        if settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Install a CUDA build of PyTorch and "
                "check your NVIDIA driver, or run with --mock."
            )

    # -- lazy loaders ------------------------------------------------------

    def _load_shape_pipeline(self, report: ProgressFn):
        if self._shape_pipeline is not None:
            return self._shape_pipeline
        report(
            "loading",
            0.02,
            f"Loading shape model {self.settings.model_path}/"
            f"{self.settings.shape_subfolder} (first run downloads ~5 GB)",
        )
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            self.settings.model_path,
            subfolder=self.settings.shape_subfolder,
            variant="fp16",
            use_safetensors=True,
            device=self.settings.device,
        )
        if self.settings.enable_flashvdm:
            # 'mc' marching cubes needs no extra compiled deps (dmc needs diso).
            pipeline.enable_flashvdm(mc_algo="mc")
        # NOTE: we deliberately do NOT call pipeline.enable_model_cpu_offload()
        # here. The shape pipeline's implementation of it is broken upstream
        # (it references a nonexistent `self.components`, and it also flips
        # `self.device` to "cpu" while __call__ still reads `self.device`,
        # causing device-mismatch errors). Shape generation peaks around
        # 5-6 GB in fp16, so it runs directly on the GPU on an 8 GB card.
        # VRAM for the two-stage run is instead managed by moving the shape
        # pipeline to the CPU before the (heavier) texture stage — see
        # generate(). The texture pipeline's offload is a separate, working
        # implementation that delegates to real diffusers pipelines.
        self._shape_pipeline = pipeline
        return pipeline

    def _load_paint_pipeline(self, report: ProgressFn):
        if self._paint_pipeline is not None:
            return self._paint_pipeline
        if self._texture_error is not None:
            raise RuntimeError(self._texture_error)
        report(
            "loading",
            0.55,
            "Loading texture model (first run downloads several GB)",
        )
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            pipeline = Hunyuan3DPaintPipeline.from_pretrained(
                self.settings.texgen_model_path,
                subfolder=self.settings.paint_subfolder,
            )
            if self.settings.low_vram:
                pipeline.enable_model_cpu_offload()
            self._paint_pipeline = pipeline
            return pipeline
        except Exception as e:  # extension not compiled, OOM, download failure...
            self._texture_error = (
                f"Texture pipeline unavailable: {e}. Did you run setup with "
                "--texture to compile custom_rasterizer/differentiable_renderer?"
            )
            raise RuntimeError(self._texture_error) from e

    def _get_rembg(self):
        if self._rembg is None:
            from hy3dgen.rembg import BackgroundRemover

            self._rembg = BackgroundRemover()
        return self._rembg

    # -- generation --------------------------------------------------------

    def generate(
        self,
        views: Dict[str, Image.Image],
        params: GenerationParams,
        out_dir: Path,
        report: ProgressFn,
    ) -> Path:
        import torch

        pipeline = self._load_shape_pipeline(report)
        # A previous job may have parked the shape pipeline on the CPU to make
        # room for the texture stage; make sure it's back on the GPU.
        if self.settings.device.startswith("cuda"):
            pipeline.to("cuda")

        # 1) Background removal. The model expects RGBA with the object cut
        # out; only skip when the photo already has an alpha channel.
        report("preprocess", 0.05, "Removing photo backgrounds")
        processed: Dict[str, Image.Image] = {}
        for name, img in views.items():
            if params.remove_background or img.mode != "RGBA":
                img = self._get_rembg()(img.convert("RGB"))
            processed[name] = img
            img.save(out_dir / f"input_{name}.png")

        # 2) Shape generation.
        total_steps = max(params.steps, 1)

        def on_step(step_idx, _timestep, _outputs):
            frac = 0.15 + 0.5 * min((step_idx + 1) / total_steps, 1.0)
            report(
                "shape",
                frac,
                f"Generating geometry — diffusion step {step_idx + 1}/{total_steps}",
            )

        report("shape", 0.15, f"Generating geometry ({params.steps} steps)")
        generator = torch.Generator().manual_seed(params.seed)
        mesh = pipeline(
            image=processed,
            num_inference_steps=params.steps,
            guidance_scale=params.guidance_scale,
            octree_resolution=params.octree_resolution,
            num_chunks=self.settings.num_chunks,
            generator=generator,
            output_type="trimesh",
            callback=on_step,
            callback_steps=1,
        )[0]

        # 3) Mesh cleanup + decimation (mandatory before texturing on 8 GB).
        report("postprocess", 0.68, "Cleaning mesh (floaters, degenerate faces)")
        from hy3dgen.shapegen import (
            DegenerateFaceRemover,
            FaceReducer,
            FloaterRemover,
        )

        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=self.settings.max_faces)

        if self.settings.device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

        shape_path = out_dir / "model_shape.glb"
        mesh.export(str(shape_path))

        # 4) Optional texture painting, conditioned on the front photo.
        if params.texture:
            try:
                # Free the shape pipeline from VRAM so the texture models fit
                # alongside it on an 8 GB card (shape ~6 GB + texture ~3.5 GB
                # would otherwise OOM). It's moved back to the GPU at the start
                # of the next job.
                if self.settings.low_vram and self.settings.device.startswith("cuda"):
                    self._shape_pipeline.to("cpu")
                    torch.cuda.empty_cache()
                    gc.collect()
                paint = self._load_paint_pipeline(report)
                report(
                    "texture",
                    0.72,
                    "Painting texture (slow on 8 GB VRAM — this can take "
                    "10+ minutes)",
                )
                mesh = paint(mesh, image=processed["front"])
                try:
                    normalize_material_for_viewers(mesh)
                except Exception:
                    logger.exception("Could not normalize the painted material")
                if self.settings.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                report("texture", 0.9, "Texture painted")
            except Exception as e:
                logger.exception("Texture stage failed; keeping untextured mesh")
                report(
                    "warning",
                    0.9,
                    f"Texture painting failed — exported the untextured mesh "
                    f"instead. Cause: {e}",
                )

        report("export", 0.95, "Exporting GLB")
        final_path = out_dir / "model.glb"
        mesh.export(str(final_path))
        return final_path
