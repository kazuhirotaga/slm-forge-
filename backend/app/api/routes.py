import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.db_models import Dataset, Job, JobStatus, JobType
from app.models.schemas import (
    BaseModelInfo,
    DatasetResponse,
    ExportJobCreate,
    InferenceRequest,
    InferenceResponse,
    JobResponse,
    TrainJobCreate,
)
from app.services.dataset import save_dataset
from app.services.inference import run_inference
from app.services.job_runner import job_runner

router = APIRouter(prefix="/api")

BASE_MODELS = [
    BaseModelInfo(
        id="microsoft/Phi-3-mini-4k-instruct",
        name="Phi-3 Mini 4K",
        params="3.8B",
        description="Microsoft の軽量 instruct モデル。エッジ向けに最適。",
        recommended=True,
    ),
    BaseModelInfo(
        id="Qwen/Qwen2.5-0.5B-Instruct",
        name="Qwen2.5 0.5B",
        params="0.5B",
        description="超軽量。スマホ・組み込み向け。",
        recommended=True,
    ),
    BaseModelInfo(
        id="Qwen/Qwen2.5-1.5B-Instruct",
        name="Qwen2.5 1.5B",
        params="1.5B",
        description="性能とサイズのバランスが良い。",
    ),
    BaseModelInfo(
        id="google/gemma-2-2b-it",
        name="Gemma 2 2B",
        params="2B",
        description="Google の instruct モデル。",
    ),
]


@router.get("/health")
def health():
    return {"status": "ok", "app": settings.app_name}


@router.get("/models/base", response_model=list[BaseModelInfo])
def list_base_models():
    return BASE_MODELS


@router.get("/datasets", response_model=list[DatasetResponse])
def list_datasets(db: Session = Depends(get_db)):
    return db.query(Dataset).order_by(Dataset.created_at.desc()).all()


@router.post("/datasets", response_model=DatasetResponse)
async def upload_dataset(
    name: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(400, "ファイル名がありません")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".jsonl", ".csv", ".json"}:
        raise HTTPException(400, "対応形式: .jsonl, .csv, .json")

    upload_dir = settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid.uuid4().hex}{suffix}"

    max_bytes = settings.max_upload_mb * 1024 * 1024
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(400, f"ファイルサイズ上限: {settings.max_upload_mb}MB")
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise

    try:
        dataset = save_dataset(db, name=name, source_path=dest)
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(exc)) from exc

    return dataset


@router.get("/jobs", response_model=list[JobResponse])
def list_jobs(db: Session = Depends(get_db)):
    return db.query(Job).order_by(Job.created_at.desc()).all()


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(404, "ジョブが見つかりません")
    return job


@router.post("/jobs/train", response_model=JobResponse)
def create_train_job(payload: TrainJobCreate, db: Session = Depends(get_db)):
    dataset = db.get(Dataset, payload.dataset_id)
    if not dataset:
        raise HTTPException(404, "データセットが見つかりません")

    config = {
        "epochs": payload.epochs,
        "learning_rate": payload.learning_rate,
        "batch_size": payload.batch_size,
        "lora_rank": payload.lora_rank,
        "max_seq_length": payload.max_seq_length,
    }

    job = Job(
        type=JobType.TRAIN,
        status=JobStatus.PENDING,
        base_model=payload.base_model,
        dataset_id=payload.dataset_id,
        config_json=json.dumps(config),
        message="キューに追加されました",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    job_runner.submit_train(job)
    return job


@router.post("/jobs/{train_job_id}/export", response_model=JobResponse)
def create_export_job(
    train_job_id: int,
    payload: ExportJobCreate,
    db: Session = Depends(get_db),
):
    train_job = db.get(Job, train_job_id)
    if not train_job or train_job.type != JobType.TRAIN:
        raise HTTPException(404, "学習ジョブが見つかりません")
    if train_job.status != JobStatus.COMPLETED:
        raise HTTPException(400, "学習が完了していません")

    job = Job(
        type=JobType.EXPORT,
        status=JobStatus.PENDING,
        base_model=train_job.base_model,
        config_json=json.dumps({"quantization": payload.quantization, "train_job_id": train_job_id}),
        message="エクスポートキューに追加されました",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    job_runner.submit_export(job, train_job_id)
    return job


@router.post("/inference", response_model=InferenceResponse)
def inference(payload: InferenceRequest, db: Session = Depends(get_db)):
    job = db.get(Job, payload.job_id)
    if not job or job.status != JobStatus.COMPLETED or not job.output_path:
        raise HTTPException(404, "利用可能な学習済みモデルが見つかりません")

    try:
        text = run_inference(
            model_path=job.output_path,
            prompt=payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
        )
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc

    return InferenceResponse(text=text, model_path=job.output_path)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    dataset = db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(404, "データセットが見つかりません")

    active_job = (
        db.query(Job)
        .filter(
            Job.dataset_id == dataset_id,
            Job.status.in_([JobStatus.PENDING, JobStatus.RUNNING]),
        )
        .first()
    )
    if active_job:
        raise HTTPException(
            409,
            f"データセットは実行中のジョブ (#{active_job.id}) で使用されているため削除できません",
        )

    Path(dataset.file_path).unlink(missing_ok=True)
    db.delete(dataset)
    db.commit()
    return {"ok": True}
