from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    TRAIN = "train"
    EXPORT = "export"


class BaseModelInfo(BaseModel):
    id: str
    name: str
    params: str
    description: str
    recommended: bool = False


class DatasetResponse(BaseModel):
    id: int
    name: str
    filename: str
    row_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class TrainJobCreate(BaseModel):
    dataset_id: int
    base_model: str = "microsoft/Phi-3-mini-4k-instruct"
    epochs: int = Field(default=3, ge=1, le=20)
    learning_rate: float = Field(default=2e-4, gt=0)
    batch_size: int = Field(default=2, ge=1, le=16)
    lora_rank: int = Field(default=16, ge=4, le=128)
    max_seq_length: int = Field(default=512, ge=128, le=4096)


class ExportJobCreate(BaseModel):
    quantization: str = Field(default="q4_k_m", pattern="^(q4_k_m|q8_0|f16)$")


class JobResponse(BaseModel):
    id: int
    type: JobType
    status: JobStatus
    progress: float
    message: str
    base_model: str | None
    dataset_id: int | None
    output_path: str | None
    error: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class InferenceRequest(BaseModel):
    job_id: int
    prompt: str
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0, le=2)


class InferenceResponse(BaseModel):
    text: str
    model_path: str
