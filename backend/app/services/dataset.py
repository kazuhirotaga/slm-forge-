import csv
import json
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.db_models import Dataset


def _count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _normalize_to_jsonl(source: Path, dest: Path) -> int:
    """CSV / JSONL を instruction 形式 JSONL に正規化する。"""
    suffix = source.suffix.lower()
    rows: list[dict] = []

    if suffix == ".jsonl":
        with source.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                rows.append(_to_instruction(item))
    elif suffix == ".csv":
        with source.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(_to_instruction(row))
    elif suffix == ".json":
        data = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = [_to_instruction(item) for item in data]
        else:
            rows = [_to_instruction(data)]
    else:
        raise ValueError(f"未対応の形式: {suffix}")

    with dest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)


def _to_instruction(item: dict) -> dict:
    if "text" in item:
        return {"text": item["text"]}
    instruction = item.get("instruction") or item.get("prompt") or item.get("input") or ""
    output = item.get("output") or item.get("response") or item.get("answer") or ""
    if instruction and output:
        text = (
            f"<|user|>\n{instruction}<|end|>\n"
            f"<|assistant|>\n{output}<|end|>"
        )
        return {"text": text}
    if "messages" in item:
        parts = []
        for msg in item["messages"]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            tag = "user" if role == "user" else "assistant"
            parts.append(f"<|{tag}|>\n{content}<|end|>")
        return {"text": "\n".join(parts)}
    raise ValueError(f"変換できないデータ形式: {list(item.keys())}")


def save_dataset(db: Session, name: str, source_path: Path) -> Dataset:
    dest_dir = settings.data_dir / "processed"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{source_path.stem}.jsonl"
    row_count = _normalize_to_jsonl(source_path, dest_path)

    dataset = Dataset(
        name=name,
        filename=source_path.name,
        file_path=str(dest_path),
        row_count=row_count,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset
