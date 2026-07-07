"""In-process job queue.

One worker thread serializes GPU work (a single 8 GB card can't run two
generations at once). Job metadata is persisted as job.json inside each
job's output folder so history survives server restarts.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

from PIL import Image

from .pipelines.base import GenerationParams, Pipeline

logger = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | done | failed
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting in queue"
    views: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    warning: Optional[str] = None
    model_url: Optional[str] = None

    def public(self) -> dict:
        return asdict(self)


class JobManager:
    def __init__(self, pipeline: Pipeline, output_dir: Path):
        self.pipeline = pipeline
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: Dict[str, Job] = {}
        self._queue: "queue.Queue[tuple[Job, dict, GenerationParams]]" = queue.Queue()
        self._lock = threading.Lock()
        self._load_history()
        self._worker = threading.Thread(
            target=self._run_worker, name="generation-worker", daemon=True
        )
        self._worker.start()

    # -- public API ----------------------------------------------------------

    def submit(self, views: Dict[str, Image.Image], params: GenerationParams) -> Job:
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        job = Job(
            id=job_id,
            views=sorted(views.keys()),
            params=asdict(params),
        )
        with self._lock:
            self.jobs[job_id] = job
        self.job_dir(job_id).mkdir(parents=True, exist_ok=True)
        self._persist(job)
        self._queue.put((job, views, params))
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def list(self) -> list:
        return sorted(
            (j.public() for j in self.jobs.values()),
            key=lambda j: j["created_at"],
            reverse=True,
        )

    def job_dir(self, job_id: str) -> Path:
        return self.output_dir / job_id

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    # -- worker --------------------------------------------------------------

    def _run_worker(self) -> None:
        while True:
            job, views, params = self._queue.get()
            job.status = "running"
            job.started_at = time.time()
            job.message = "Starting"

            def report(stage: str, progress: float, message: str) -> None:
                if stage == "warning":
                    job.warning = message
                    logger.warning("[%s] %s", job.id, message)
                    return
                job.stage = stage
                job.progress = round(min(max(progress, 0.0), 1.0), 3)
                job.message = message
                logger.info("[%s] %s %.0f%% — %s", job.id, stage, progress * 100, message)

            try:
                out = self.pipeline.generate(views, params, self.job_dir(job.id), report)
                job.status = "done"
                job.stage = "done"
                job.progress = 1.0
                job.model_url = f"/api/jobs/{job.id}/model.glb"
                job.message = f"Done ({out.name})"
            except Exception as e:
                logger.error("Job %s failed:\n%s", job.id, traceback.format_exc())
                job.status = "failed"
                job.stage = "failed"
                job.error = str(e)
                job.message = f"Failed: {e}"
            finally:
                job.finished_at = time.time()
                self._persist(job)
                self._queue.task_done()

    # -- persistence -----------------------------------------------------------

    def _persist(self, job: Job) -> None:
        try:
            (self.job_dir(job.id) / "job.json").write_text(
                json.dumps(job.public(), indent=2)
            )
        except OSError:
            logger.warning("Could not persist job %s", job.id)

    def _load_history(self) -> None:
        for job_file in sorted(self.output_dir.glob("*/job.json")):
            try:
                data = json.loads(job_file.read_text())
                job = Job(**data)
                if job.status == "running":  # server died mid-job
                    job.status = "failed"
                    job.error = "Interrupted by server restart"
                    job.message = job.error
                self.jobs[job.id] = job
            except Exception:
                logger.warning("Skipping unreadable %s", job_file)
