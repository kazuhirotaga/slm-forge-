from collections.abc import Callable
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.db_models import Dataset


def _detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_lora_training(
    job_id: int,
    dataset_id: int | None,
    base_model: str,
    config: dict,
    on_progress: Callable[[float, str], None],
) -> Path:
    if not dataset_id:
        raise ValueError("dataset_id が必要です")

    db = SessionLocal()
    try:
        dataset = db.get(Dataset, dataset_id)
        if not dataset:
            raise ValueError(f"データセット {dataset_id} が見つかりません")
        dataset_path = dataset.file_path
    finally:
        db.close()

    device = _detect_device()
    use_quantization = device == "cuda"

    on_progress(5.0, f"ベースモデルを読み込み中 ({base_model})...")

    output_dir = settings.exports_dir / "checkpoints" / f"job_{job_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {"trust_remote_code": True}
    if use_quantization:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32 if device == "cpu" else torch.float16

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    if use_quantization:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.get("lora_rank", 16),
        lora_alpha=config.get("lora_rank", 16) * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)

    on_progress(15.0, "データセットを読み込み中...")

    data = load_dataset("json", data_files=dataset_path, split="train")

    epochs = config.get("epochs", 3)
    batch_size = config.get("batch_size", 2)
    learning_rate = config.get("learning_rate", 2e-4)
    max_seq_length = config.get("max_seq_length", 512)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        fp16=device != "cpu",
        bf16=False,
        optim="adamw_torch",
        warmup_ratio=0.03,
        report_to="none",
        remove_unused_columns=False,
        max_length=max_seq_length,
        dataset_text_field="text",
    )

    on_progress(25.0, "LoRA ファインチューニングを実行中...")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=data,
        processing_class=tokenizer,
    )

    class HFProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.max_steps > 0:
                pct = 25.0 + (state.global_step / state.max_steps) * 65.0
                loss = logs.get("loss", "") if logs else ""
                on_progress(pct, f"学習中 step {state.global_step}/{state.max_steps} loss={loss}")

    trainer.add_callback(HFProgressCallback())
    trainer.train()

    on_progress(92.0, "モデルを保存中...")
    final_path = output_dir / "final"
    trainer.save_model(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    on_progress(100.0, "完了")
    return final_path
