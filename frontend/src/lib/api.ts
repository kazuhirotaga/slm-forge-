export type Dataset = {
  id: number;
  name: string;
  filename: string;
  row_count: number;
  created_at: string;
};

export type BaseModel = {
  id: string;
  name: string;
  params: string;
  description: string;
  recommended: boolean;
};

export type Job = {
  id: number;
  type: "train" | "export";
  status: "pending" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  message: string;
  base_model: string | null;
  dataset_id: number | null;
  output_path: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
};

const API = "/api";

export async function fetchBaseModels(): Promise<BaseModel[]> {
  const res = await fetch(`${API}/models/base`);
  if (!res.ok) throw new Error("ベースモデルの取得に失敗しました");
  return res.json();
}

export async function fetchDatasets(): Promise<Dataset[]> {
  const res = await fetch(`${API}/datasets`);
  if (!res.ok) throw new Error("データセットの取得に失敗しました");
  return res.json();
}

export async function uploadDataset(name: string, file: File): Promise<Dataset> {
  const form = new FormData();
  form.append("name", name);
  form.append("file", file);
  const res = await fetch(`${API}/datasets`, { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "アップロードに失敗しました");
  }
  return res.json();
}

export async function createTrainJob(params: {
  dataset_id: number;
  base_model: string;
  epochs: number;
  learning_rate: number;
  batch_size: number;
  lora_rank: number;
}): Promise<Job> {
  const res = await fetch(`${API}/jobs/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok) throw new Error("学習ジョブの作成に失敗しました");
  return res.json();
}

export async function createExportJob(
  trainJobId: number,
  quantization: string
): Promise<Job> {
  const res = await fetch(`${API}/jobs/${trainJobId}/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quantization }),
  });
  if (!res.ok) throw new Error("エクスポートジョブの作成に失敗しました");
  return res.json();
}

export async function fetchJob(jobId: number): Promise<Job> {
  const res = await fetch(`${API}/jobs/${jobId}`);
  if (!res.ok) throw new Error("ジョブの取得に失敗しました");
  return res.json();
}

export async function runInference(
  jobId: number,
  prompt: string
): Promise<string> {
  const res = await fetch(`${API}/inference`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ job_id: jobId, prompt }),
  });
  if (!res.ok) throw new Error("推論に失敗しました");
  const data = await res.json();
  return data.text;
}
