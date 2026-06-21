# SLM Forge

ローカル環境で小規模言語モデル（SLM）をファインチューニングし、エッジデバイス向けにエクスポートするプラットフォーム。

## 機能

- **ファインチューニング**: Phi-3, Qwen2.5, Gemma 等のベースモデルを LoRA で学習
- **データセット管理**: JSONL / CSV アップロード、instruction 形式への自動変換
- **エッジエクスポート**: GGUF 形式への変換（llama.cpp 互換）
- **Web UI**: ノーコード風ウィザード（データ → 学習 → エクスポート）

## アーキテクチャ

```
┌─────────────┐     REST API      ┌──────────────────┐
│  Next.js UI │ ◄──────────────► │  FastAPI Backend │
└─────────────┘                   │  ┌────────────┐  │
                                  │  │ Job Queue  │  │
                                  │  └─────┬──────┘  │
                                  └────────┼─────────┘
                                           │
                    ┌──────────────────────┼──────────────────────┐
                    ▼                      ▼                      ▼
              LoRA Training          Model Registry           GGUF Export
           (transformers+peft)         (SQLite)              (llama.cpp)
```

## クイックスタート

### 1. バックエンド

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. フロントエンド

```bash
cd frontend
npm install
npm run dev
```

ブラウザで http://localhost:3000 を開く。

### 3. GPU（推奨）

CUDA 対応 GPU がある場合、PyTorch CUDA 版をインストール:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

GPU がない場合は CPU でも動作します（学習は非常に遅くなります）。

## ディレクトリ構成

```
slm-forge/
├── backend/          # FastAPI + 学習パイプライン
├── frontend/         # Next.js ダッシュボード
├── data/             # アップロードされたデータセット
├── exports/          # エクスポート済みモデル
└── scripts/          # GGUF 変換等のユーティリティ
```

## API 概要

| エンドポイント | 説明 |
|---|---|
| `POST /api/datasets` | データセットアップロード |
| `GET /api/models/base` | 利用可能なベースモデル一覧 |
| `POST /api/jobs/train` | ファインチューニングジョブ開始 |
| `GET /api/jobs/{id}` | ジョブ進捗取得 |
| `POST /api/jobs/{id}/export` | GGUF エクスポート |
| `POST /api/inference` | 学習済みモデルで推論 |

## ライセンス

MIT
