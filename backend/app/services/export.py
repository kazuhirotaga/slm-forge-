import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from app.core.config import settings


def export_to_gguf(
    model_path: Path,
    job_id: int,
    quantization: str = "q4_k_m",
    on_progress: Callable[[float, str], None] | None = None,
) -> Path:
    """学習済みモデルをエッジ向け GGUF にエクスポートする。

    llama.cpp の convert スクリプトが利用可能な場合は GGUF 変換を実行。
    未インストールの場合は HuggingFace 形式 + メタデータを出力する。
    """
    if on_progress:
        on_progress(10.0, "エクスポート準備中...")

    export_dir = settings.exports_dir / "gguf" / f"job_{job_id}"
    export_dir.mkdir(parents=True, exist_ok=True)

    hf_export = export_dir / "hf_model"
    if hf_export.exists():
        shutil.rmtree(hf_export)
    shutil.copytree(model_path, hf_export)

    gguf_path = export_dir / f"model-{quantization}.gguf"
    convert_script = _find_llama_cpp_convert()

    if convert_script and on_progress:
        on_progress(30.0, "GGUF 変換中 (llama.cpp)...")
        _run_gguf_conversion(convert_script, hf_export, gguf_path, quantization, on_progress)
    else:
        if on_progress:
            on_progress(
                50.0,
                "llama.cpp が見つかりません。HuggingFace 形式でエクスポートしました。"
                " scripts/export_gguf.ps1 を参照してください。",
            )
        readme = export_dir / "EXPORT_README.txt"
        readme.write_text(
            "HuggingFace 形式のモデルが hf_model/ に保存されています。\n"
            "GGUF 変換には llama.cpp をインストールし scripts/export_gguf.ps1 を実行してください。\n"
            f"量子化: {quantization}\n",
            encoding="utf-8",
        )
        gguf_path = export_dir

    if on_progress:
        on_progress(100.0, "エクスポート完了")

    return gguf_path


def _find_llama_cpp_convert() -> Path | None:
    candidates = [
        Path("llama.cpp/convert_hf_to_gguf.py"),
        Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
        settings.exports_dir.parent / "llama.cpp" / "convert_hf_to_gguf.py",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _run_gguf_conversion(
    script: Path,
    model_path: Path,
    output_path: Path,
    quantization: str,
    on_progress: Callable[[float, str], None],
) -> None:
    f16_path = output_path.with_suffix(".f16.gguf")
    subprocess.run(
        ["python", str(script), str(model_path), "--outfile", str(f16_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    on_progress(70.0, "量子化中...")

    quantize_bin = script.parent / "llama-quantize"
    if quantization != "f16" and quantize_bin.exists():
        subprocess.run(
            [str(quantize_bin), str(f16_path), str(output_path), quantization.upper()],
            check=True,
            capture_output=True,
            text=True,
        )
        f16_path.unlink(missing_ok=True)
    else:
        f16_path.rename(output_path)
