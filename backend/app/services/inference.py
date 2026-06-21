from collections.abc import Callable
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_inference(model_path: str, prompt: str, max_new_tokens: int, temperature: float) -> str:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"モデルが見つかりません: {model_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32

    adapter_config = path / "adapter_config.json"
    if adapter_config.exists():
        import json

        config = json.loads(adapter_config.read_text(encoding="utf-8"))
        base_model = config.get("base_model_name_or_path")
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        model = PeftModel.from_pretrained(base, str(path)).to(device)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=dtype, trust_remote_code=True
        ).to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return generated.strip()
