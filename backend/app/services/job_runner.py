import json
import queue
import threading
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.db_models import Job, JobStatus, JobType
from app.services.export import export_to_gguf
from app.services.training import run_lora_training


class JobRunner:
    """学習・エクスポートジョブを単一ワーカースレッドで直列実行する。

    ローカルの単一 GPU を前提としているため、複数の学習/エクスポートを
    同時に走らせると GPU メモリを奪い合って両方とも失敗しかねない。
    そのため投入されたジョブはキューに積み、ワーカーが1件ずつ処理する。
    """

    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def submit_train(self, job: Job) -> None:
        self._queue.put(("train", job.id, None))

    def submit_export(self, job: Job, train_job_id: int) -> None:
        self._queue.put(("export", job.id, train_job_id))

    def _worker_loop(self) -> None:
        while True:
            kind, job_id, extra = self._queue.get()
            try:
                if kind == "train":
                    self._run_train(job_id)
                else:
                    self._run_export(job_id, extra)
            finally:
                self._queue.task_done()

    def _get_session(self) -> Session:
        from app.core.database import SessionLocal

        return SessionLocal()

    def _update_job(self, job_id: int, **kwargs) -> Job | None:
        db = self._get_session()
        try:
            job = db.get(Job, job_id)
            if not job:
                return None
            for key, value in kwargs.items():
                setattr(job, key, value)
            job.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(job)
            return job
        finally:
            db.close()

    def _run_train(self, job_id: int) -> None:
        db = self._get_session()
        try:
            job = db.get(Job, job_id)
            if not job:
                return
            config = json.loads(job.config_json or "{}")
            job.status = JobStatus.RUNNING
            job.message = "学習を開始しています..."
            db.commit()

            def on_progress(progress: float, message: str):
                self._update_job(job_id, progress=progress, message=message)

            output_path = run_lora_training(
                job_id=job_id,
                dataset_id=job.dataset_id,
                base_model=job.base_model or settings.default_base_model,
                config=config,
                on_progress=on_progress,
            )

            self._update_job(
                job_id,
                status=JobStatus.COMPLETED,
                progress=100.0,
                message="学習が完了しました",
                output_path=str(output_path),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status=JobStatus.FAILED,
                error=str(exc),
                message="学習に失敗しました",
            )
        finally:
            db.close()

    def _run_export(self, job_id: int, train_job_id: int) -> None:
        db = self._get_session()
        try:
            job = db.get(Job, job_id)
            train_job = db.get(Job, train_job_id)
            if not job or not train_job or not train_job.output_path:
                self._update_job(
                    job_id,
                    status=JobStatus.FAILED,
                    error="学習済みモデルが見つかりません",
                )
                return

            config = json.loads(job.config_json or "{}")
            job.status = JobStatus.RUNNING
            job.message = "GGUF エクスポートを開始しています..."
            db.commit()

            def on_progress(progress: float, message: str):
                self._update_job(job_id, progress=progress, message=message)

            output_path = export_to_gguf(
                model_path=Path(train_job.output_path),
                job_id=job_id,
                quantization=config.get("quantization", "q4_k_m"),
                on_progress=on_progress,
            )

            self._update_job(
                job_id,
                status=JobStatus.COMPLETED,
                progress=100.0,
                message="エクスポートが完了しました",
                output_path=str(output_path),
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status=JobStatus.FAILED,
                error=str(exc),
                message="エクスポートに失敗しました",
            )
        finally:
            db.close()


job_runner = JobRunner()
