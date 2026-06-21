# GGUF エクスポート手順 (Windows)

## 1. llama.cpp をクローン

```powershell
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
```

## 2. 変換

```powershell
python convert_hf_to_gguf.py "..\exports\checkpoints\job_1\final" --outfile model.f16.gguf
```

## 3. 量子化 (エッジ向け)

```powershell
.\build\bin\Release\llama-quantize.exe model.f16.gguf model-q4_k_m.gguf Q4_K_M
```

Q4_K_M は約 4bit 量子化で、メモリ使用量と品質のバランスが良いです。

## 4. 推論テスト

```powershell
.\build\bin\Release\llama-cli.exe -m model-q4_k_m.gguf -p "日本の首都は？" -n 128
```
