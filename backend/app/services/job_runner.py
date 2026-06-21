import json
import threading
from datetime import datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.db_models import Job, JobStatus, JobType
from app.services.export import export_to_gguf
from app.services.training import run_lora_training


class JobRunner:
    """バックグラウンドで学習・エクスポートジョブを実行する。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._running: set[int] = set()

    def submit_train(self, db: Session, job: Job) -> None:
        thread = threading.Thread(target=self._run_train, args=(job.id,), daemon=True)
        thread.start()

    def submit_export(self, db: Session, job: Job, train_job_id: int) -> None:
        thread = threading.Thread(
            target=self._run_export, args=(job.id, train_job_id), daemon=True
        )
        thread.start()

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
        with self._lock:
            if job_id in self._running:
                return
            self._running.add(job_id)

        try:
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
        finally:
            with self._lock:
                self._running.discard(job_id)

    def _run_export(self, job_id: int, train_job_id: int) -> None:
        with self._lock:
            if job_id in self._running:
                return
            self._running.add(job_id)

        try:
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
        finally:
            with self._lock:
                self._running.discard(job_id)


job_runner = JobRunner()
