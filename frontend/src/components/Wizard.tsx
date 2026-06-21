"use client";

import { useCallback, useEffect, useState } from "react";
import {
  BaseModel,
  Dataset,
  Job,
  createExportJob,
  createTrainJob,
  fetchBaseModels,
  fetchDatasets,
  fetchJob,
  runInference,
  uploadDataset,
} from "@/lib/api";

const STEPS = ["データ", "モデル", "学習", "エクスポート", "テスト"];

export default function Wizard() {
  const [step, setStep] = useState(0);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [baseModels, setBaseModels] = useState<BaseModel[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<number | null>(null);
  const [selectedModel, setSelectedModel] = useState("");
  const [uploadName, setUploadName] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [trainJob, setTrainJob] = useState<Job | null>(null);
  const [exportJob, setExportJob] = useState<Job | null>(null);
  const [quantization, setQuantization] = useState("q4_k_m");
  const [prompt, setPrompt] = useState("SLMとは何ですか？");
  const [inferenceResult, setInferenceResult] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [trainConfig, setTrainConfig] = useState({
    epochs: 3,
    learning_rate: 2e-4,
    batch_size: 2,
    lora_rank: 16,
  });

  const load = useCallback(async () => {
    try {
      const [ds, models] = await Promise.all([
        fetchDatasets(),
        fetchBaseModels(),
      ]);
      setDatasets(ds);
      setBaseModels(models);
      if (models.length && !selectedModel) {
        setSelectedModel(models.find((m) => m.recommended)?.id ?? models[0].id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "読み込みエラー");
    }
  }, [selectedModel]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!trainJob || ["completed", "failed"].includes(trainJob.status)) return;
    const timer = setInterval(async () => {
      const updated = await fetchJob(trainJob.id);
      setTrainJob(updated);
    }, 2000);
    return () => clearInterval(timer);
  }, [trainJob]);

  useEffect(() => {
    if (!exportJob || ["completed", "failed"].includes(exportJob.status)) return;
    const timer = setInterval(async () => {
      const updated = await fetchJob(exportJob.id);
      setExportJob(updated);
    }, 2000);
    return () => clearInterval(timer);
  }, [exportJob]);

  async function handleUpload() {
    if (!uploadFile || !uploadName) return;
    setLoading(true);
    setError("");
    try {
      const ds = await uploadDataset(uploadName, uploadFile);
      setDatasets((prev) => [ds, ...prev]);
      setSelectedDataset(ds.id);
      setUploadName("");
      setUploadFile(null);
      setStep(1);
    } catch (e) {
      setError(e instanceof Error ? e.message : "アップロード失敗");
    } finally {
      setLoading(false);
    }
  }

  async function handleTrain() {
    if (!selectedDataset || !selectedModel) return;
    setLoading(true);
    setError("");
    try {
      const job = await createTrainJob({
        dataset_id: selectedDataset,
        base_model: selectedModel,
        ...trainConfig,
      });
      setTrainJob(job);
      setStep(2);
    } catch (e) {
      setError(e instanceof Error ? e.message : "学習開始失敗");
    } finally {
      setLoading(false);
    }
  }

  async function handleExport() {
    if (!trainJob) return;
    setLoading(true);
    setError("");
    try {
      const job = await createExportJob(trainJob.id, quantization);
      setExportJob(job);
      setStep(3);
    } catch (e) {
      setError(e instanceof Error ? e.message : "エクスポート開始失敗");
    } finally {
      setLoading(false);
    }
  }

  async function handleInference() {
    if (!trainJob) return;
    setLoading(true);
    setError("");
    try {
      const text = await runInference(trainJob.id, prompt);
      setInferenceResult(text);
    } catch (e) {
      setError(e instanceof Error ? e.message : "推論失敗");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <h1 style={styles.title}>SLM Forge</h1>
        <p style={styles.subtitle}>
          データをアップロード → ファインチューニング → エッジ向けエクスポート
        </p>
      </header>

      <nav style={styles.steps}>
        {STEPS.map((label, i) => (
          <div
            key={label}
            style={{
              ...styles.stepItem,
              ...(i === step ? styles.stepActive : {}),
              ...(i < step ? styles.stepDone : {}),
            }}
          >
            <span style={styles.stepNum}>{i + 1}</span>
            {label}
          </div>
        ))}
      </nav>

      {error && <div style={styles.error}>{error}</div>}

      <main style={styles.main}>
        {step === 0 && (
          <section style={styles.card}>
            <h2>データセットをアップロード</h2>
            <p style={styles.hint}>
              JSONL / CSV / JSON 形式。{" "}
              <code>instruction</code> + <code>output</code> 列、または{" "}
              <code>messages</code> 形式に対応。
            </p>
            <div style={styles.formGroup}>
              <label>データセット名</label>
              <input
                style={styles.input}
                value={uploadName}
                onChange={(e) => setUploadName(e.target.value)}
                placeholder="例: カスタマーサポートFAQ"
              />
            </div>
            <div style={styles.formGroup}>
              <label>ファイル</label>
              <input
                type="file"
                accept=".jsonl,.csv,.json"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
              />
            </div>
            {datasets.length > 0 && (
              <div style={styles.formGroup}>
                <label>既存データセット</label>
                <select
                  style={styles.input}
                  value={selectedDataset ?? ""}
                  onChange={(e) =>
                    setSelectedDataset(Number(e.target.value) || null)
                  }
                >
                  <option value="">選択してください</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.row_count} 行)
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div style={styles.actions}>
              <button
                style={styles.btnPrimary}
                disabled={loading || (!uploadFile && !selectedDataset)}
                onClick={() => {
                  if (uploadFile && uploadName) handleUpload();
                  else if (selectedDataset) setStep(1);
                }}
              >
                次へ
              </button>
            </div>
          </section>
        )}

        {step === 1 && (
          <section style={styles.card}>
            <h2>ベースモデルを選択</h2>
            <div style={styles.modelGrid}>
              {baseModels.map((m) => (
                <button
                  key={m.id}
                  style={{
                    ...styles.modelCard,
                    ...(selectedModel === m.id ? styles.modelSelected : {}),
                  }}
                  onClick={() => setSelectedModel(m.id)}
                >
                  {m.recommended && <span style={styles.badge}>推奨</span>}
                  <strong>{m.name}</strong>
                  <span style={styles.params}>{m.params}</span>
                  <p style={styles.modelDesc}>{m.description}</p>
                </button>
              ))}
            </div>
            <h3 style={{ marginTop: 24 }}>学習パラメータ</h3>
            <div style={styles.configGrid}>
              <label>
                Epochs
                <input
                  type="number"
                  style={styles.input}
                  value={trainConfig.epochs}
                  onChange={(e) =>
                    setTrainConfig((c) => ({
                      ...c,
                      epochs: Number(e.target.value),
                    }))
                  }
                />
              </label>
              <label>
                Batch Size
                <input
                  type="number"
                  style={styles.input}
                  value={trainConfig.batch_size}
                  onChange={(e) =>
                    setTrainConfig((c) => ({
                      ...c,
                      batch_size: Number(e.target.value),
                    }))
                  }
                />
              </label>
              <label>
                LoRA Rank
                <input
                  type="number"
                  style={styles.input}
                  value={trainConfig.lora_rank}
                  onChange={(e) =>
                    setTrainConfig((c) => ({
                      ...c,
                      lora_rank: Number(e.target.value),
                    }))
                  }
                />
              </label>
            </div>
            <div style={styles.actions}>
              <button style={styles.btnSecondary} onClick={() => setStep(0)}>
                戻る
              </button>
              <button
                style={styles.btnPrimary}
                disabled={loading || !selectedModel}
                onClick={handleTrain}
              >
                学習開始
              </button>
            </div>
          </section>
        )}

        {step === 2 && trainJob && (
          <section style={styles.card}>
            <h2>学習中</h2>
            <JobProgress job={trainJob} />
            {trainJob.status === "completed" && (
              <div style={styles.actions}>
                <button style={styles.btnPrimary} onClick={() => setStep(3)}>
                  エクスポートへ
                </button>
                <button
                  style={styles.btnSecondary}
                  onClick={() => {
                    setStep(4);
                  }}
                >
                  テスト推論へ
                </button>
              </div>
            )}
          </section>
        )}

        {step === 3 && (
          <section style={styles.card}>
            <h2>エッジ向けエクスポート</h2>
            <p style={styles.hint}>
              GGUF 形式に変換して、llama.cpp 互換のエッジデバイスで実行可能にします。
            </p>
            <div style={styles.formGroup}>
              <label>量子化</label>
              <select
                style={styles.input}
                value={quantization}
                onChange={(e) => setQuantization(e.target.value)}
              >
                <option value="q4_k_m">Q4_K_M（推奨・約4bit）</option>
                <option value="q8_0">Q8_0（高品質・約8bit）</option>
                <option value="f16">F16（非量子化）</option>
              </select>
            </div>
            {exportJob && <JobProgress job={exportJob} />}
            <div style={styles.actions}>
              {!exportJob && (
                <button
                  style={styles.btnPrimary}
                  disabled={loading || trainJob?.status !== "completed"}
                  onClick={handleExport}
                >
                  エクスポート開始
                </button>
              )}
              {exportJob?.status === "completed" && (
                <button style={styles.btnPrimary} onClick={() => setStep(4)}>
                  テスト推論へ
                </button>
              )}
            </div>
          </section>
        )}

        {step === 4 && (
          <section style={styles.card}>
            <h2>推論テスト</h2>
            <div style={styles.formGroup}>
              <label>プロンプト</label>
              <textarea
                style={{ ...styles.input, minHeight: 80 }}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
              />
            </div>
            <button
              style={styles.btnPrimary}
              disabled={loading || !trainJob}
              onClick={handleInference}
            >
              実行
            </button>
            {inferenceResult && (
              <div style={styles.result}>
                <strong>出力:</strong>
                <p>{inferenceResult}</p>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

function JobProgress({ job }: { job: Job }) {
  const statusColor: Record<string, string> = {
    pending: "var(--warning)",
    running: "var(--accent)",
    completed: "var(--success)",
    failed: "var(--error)",
  };

  return (
    <div style={styles.progressBox}>
      <div style={styles.progressHeader}>
        <span>ジョブ #{job.id}</span>
        <span style={{ color: statusColor[job.status] }}>{job.status}</span>
      </div>
      <div style={styles.progressBar}>
        <div
          style={{
            ...styles.progressFill,
            width: `${job.progress}%`,
            background:
              job.status === "failed" ? "var(--error)" : "var(--accent)",
          }}
        />
      </div>
      <p style={styles.progressMsg}>{job.message}</p>
      {job.error && <p style={{ color: "var(--error)" }}>{job.error}</p>}
      {job.output_path && (
        <p style={styles.hint}>出力: {job.output_path}</p>
      )}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: { maxWidth: 900, margin: "0 auto", padding: "32px 24px" },
  header: { marginBottom: 32 },
  title: { fontSize: 32, fontWeight: 700, letterSpacing: "-0.02em" },
  subtitle: { color: "var(--muted)", marginTop: 8 },
  steps: {
    display: "flex",
    gap: 8,
    marginBottom: 24,
    flexWrap: "wrap" as const,
  },
  stepItem: {
    display: "flex",
    alignItems: "center",
    gap: 8,
    padding: "8px 16px",
    borderRadius: 8,
    background: "var(--surface)",
    border: "1px solid var(--border)",
    fontSize: 14,
    color: "var(--muted)",
  },
  stepActive: { borderColor: "var(--accent)", color: "var(--text)" },
  stepDone: { borderColor: "var(--success)", color: "var(--success)" },
  stepNum: {
    width: 22,
    height: 22,
    borderRadius: "50%",
    background: "var(--border)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: 12,
  },
  main: {},
  card: {
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: 12,
    padding: 24,
  },
  hint: { color: "var(--muted)", fontSize: 14, margin: "12px 0" },
  formGroup: { marginBottom: 16 },
  input: {
    display: "block",
    width: "100%",
    marginTop: 6,
    padding: "10px 12px",
    background: "var(--bg)",
    border: "1px solid var(--border)",
    borderRadius: 8,
    color: "var(--text)",
  },
  actions: { display: "flex", gap: 12, marginTop: 24 },
  btnPrimary: {
    padding: "10px 20px",
    background: "var(--accent)",
    color: "#fff",
    border: "none",
    borderRadius: 8,
    fontWeight: 600,
  },
  btnSecondary: {
    padding: "10px 20px",
    background: "transparent",
    color: "var(--text)",
    border: "1px solid var(--border)",
    borderRadius: 8,
  },
  modelGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))",
    gap: 12,
    marginTop: 16,
  },
  modelCard: {
    position: "relative" as const,
    textAlign: "left" as const,
    padding: 16,
    background: "var(--bg)",
    border: "2px solid var(--border)",
    borderRadius: 10,
    color: "var(--text)",
  },
  modelSelected: { borderColor: "var(--accent)" },
  badge: {
    position: "absolute" as const,
    top: 8,
    right: 8,
    fontSize: 10,
    background: "var(--accent)",
    color: "#fff",
    padding: "2px 6px",
    borderRadius: 4,
  },
  params: { display: "block", color: "var(--muted)", fontSize: 13, marginTop: 4 },
  modelDesc: { fontSize: 13, color: "var(--muted)", marginTop: 8 },
  configGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(3, 1fr)",
    gap: 12,
    marginTop: 12,
  },
  error: {
    background: "rgba(239,68,68,0.1)",
    border: "1px solid var(--error)",
    color: "var(--error)",
    padding: 12,
    borderRadius: 8,
    marginBottom: 16,
  },
  progressBox: { marginTop: 16 },
  progressHeader: {
    display: "flex",
    justifyContent: "space-between",
    marginBottom: 8,
    fontSize: 14,
  },
  progressBar: {
    height: 8,
    background: "var(--border)",
    borderRadius: 4,
    overflow: "hidden",
  },
  progressFill: { height: "100%", transition: "width 0.3s" },
  progressMsg: { fontSize: 14, color: "var(--muted)", marginTop: 8 },
  result: {
    marginTop: 16,
    padding: 16,
    background: "var(--bg)",
    borderRadius: 8,
    border: "1px solid var(--border)",
  },
};
