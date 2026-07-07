"""photo-to-3dmodel server.

A local web app + REST API that turns a few photos (front required; back,
left, right optional) into a 3D model (GLB). The same API is what a future
iOS app will call — nothing in it is browser-specific.

Run:  python -m server.main            (real pipeline if available)
      python -m server.main --mock     (no GPU needed, placeholder meshes)
"""
from __future__ import annotations

import argparse
import io
import logging
import threading
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image

from .config import VARIANTS, Settings
from .jobs import JobManager
from .pipelines import select_pipeline
from .pipelines.base import VIEW_NAMES, GenerationParams

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("photo-to-3dmodel")

STATIC_DIR = Path(__file__).parent / "static"

settings = Settings()
app = FastAPI(title="photo-to-3dmodel", version="0.1.0")
manager: Optional[JobManager] = None


@app.on_event("startup")
def _startup() -> None:
    global manager
    pipeline = select_pipeline(settings)
    logger.info("Pipeline: %s — %s", pipeline.name, pipeline.description)
    if pipeline.name == "mock" and settings.mode == "auto":
        logger.warning(
            "Running in MOCK mode (%s). Generated models are placeholders.",
            getattr(pipeline, "reason", "unknown"),
        )
    manager = JobManager(pipeline, settings.output_dir)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {
                "name": props.name,
                "vram_gb": round(props.total_memory / 1024**3, 1),
            }
    except Exception:
        pass
    return {
        "status": "ok",
        "pipeline": manager.pipeline.name,
        "pipeline_description": manager.pipeline.description,
        "mock_reason": getattr(manager.pipeline, "reason", None),
        "gpu": gpu,
        "queue_size": manager.queue_size,
        "variant": settings.variant,
        "defaults": {
            "steps": settings.default_steps,
            "octree_resolution": settings.default_octree_resolution,
            "guidance_scale": settings.default_guidance_scale,
        },
    }


@app.post("/api/jobs")
async def create_job(
    front: UploadFile = File(..., description="Front photo (required)"),
    back: Optional[UploadFile] = File(None),
    left: Optional[UploadFile] = File(None),
    right: Optional[UploadFile] = File(None),
    steps: Optional[int] = Form(None),
    octree_resolution: Optional[int] = Form(None),
    guidance_scale: Optional[float] = Form(None),
    seed: int = Form(1234),
    texture: bool = Form(False),
    remove_background: bool = Form(True),
) -> JSONResponse:
    uploads = {"front": front, "back": back, "left": left, "right": right}
    views = {}
    for name, upload in uploads.items():
        if upload is None:
            continue
        raw = await upload.read()
        if not raw:
            continue
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
            # Keep the original mode: the pipeline auto-removes backgrounds
            # for photos without an alpha channel (JPEGs etc.), and respects
            # pre-cut-out RGBA images.
            views[name] = img
        except Exception:
            raise HTTPException(400, f"Could not decode the '{name}' image.")
    if "front" not in views:
        raise HTTPException(400, "A front photo is required.")

    params = GenerationParams(
        steps=steps or settings.default_steps,
        octree_resolution=octree_resolution or settings.default_octree_resolution,
        guidance_scale=guidance_scale or settings.default_guidance_scale,
        seed=seed,
        texture=texture,
        remove_background=remove_background,
    )
    if not 1 <= params.steps <= 100:
        raise HTTPException(400, "steps must be between 1 and 100")
    if not 16 <= params.octree_resolution <= 512:
        raise HTTPException(400, "octree_resolution must be between 16 and 512")

    job = manager.submit(views, params)
    return JSONResponse(job.public(), status_code=202)


@app.get("/api/jobs")
def list_jobs() -> list:
    return manager.list()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    return job.public()


# The pipeline always writes model.glb; other formats are converted from it
# on first request and cached in the job folder. The lock keeps concurrent
# requests from converting the same model twice.
_convert_lock = threading.Lock()


def _export_model(glb_path: Path, fmt: str) -> Path:
    import trimesh

    out_dir = glb_path.parent
    if fmt == "stl":
        # STL carries geometry only (no texture / color) — that's the format.
        out = out_dir / "model.stl"
        if not out.exists():
            trimesh.load(glb_path, force="mesh").export(str(out))
        return out
    # OBJ is a multi-file format (model.obj + material.mtl + texture image),
    # so it's served as a zip.
    out = out_dir / "model_obj.zip"
    if not out.exists():
        obj_dir = out_dir / "obj"
        obj_dir.mkdir(exist_ok=True)
        trimesh.load(glb_path, force="mesh").export(str(obj_dir / "model.obj"))
        tmp = out.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(obj_dir.iterdir()):
                zf.write(f, f.name)
        tmp.rename(out)
    return out


@app.get("/api/jobs/{job_id}/model.{fmt}")
def get_model(job_id: str, fmt: str) -> FileResponse:
    if fmt not in ("glb", "obj", "stl"):
        raise HTTPException(404, "Unknown format (glb, obj or stl)")
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    glb = manager.job_dir(job_id) / "model.glb"
    if not glb.exists():
        raise HTTPException(404, "Model not ready")
    if fmt == "glb":
        return FileResponse(
            glb, media_type="model/gltf-binary", filename=f"{job_id}.glb"
        )
    try:
        with _convert_lock:
            path = _export_model(glb, fmt)
    except Exception as e:
        logger.exception("Conversion of %s to %s failed", job_id, fmt)
        raise HTTPException(500, f"Conversion to {fmt} failed: {e}")
    if fmt == "obj":
        return FileResponse(
            path, media_type="application/zip", filename=f"{job_id}_obj.zip"
        )
    return FileResponse(path, media_type="model/stl", filename=f"{job_id}.stl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="photo-to-3dmodel server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--mock", action="store_true", help="Force mock pipeline (no GPU needed)"
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Require the real pipeline (fail instead of falling back to mock)",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=None,
        help="Shape model variant (default: turbo)",
    )
    parser.add_argument("--device", default=None, help="cuda / cpu")
    parser.add_argument(
        "--no-low-vram",
        action="store_true",
        help="Disable CPU offloading (needs ~12GB+ VRAM)",
    )
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    if args.host:
        settings.host = args.host
    if args.port:
        settings.port = args.port
    if args.mock:
        settings.mode = "mock"
    if args.real:
        settings.mode = "real"
    if args.variant:
        settings.variant = args.variant
    if args.device:
        settings.device = args.device
    if args.no_low_vram:
        settings.low_vram = False

    logger.info("Starting on http://%s:%s", settings.host, settings.port)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
