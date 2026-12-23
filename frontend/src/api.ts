export const base = import.meta.env.VITE_API_URL || "/api";
export const github = import.meta.env.VITE_GITHUB_URL;
export const docs = import.meta.env.VITE_API_URL
  ? base + "/docs"
  : "http://127.0.0.1:8000/docs";
export type Prediction = {
  predicted_class: string;
  crack_probability: number;
  non_crack_probability: number;
  inference_ms: number;
  model_version: string;
};
export type Info = {
  name: string;
  version: string;
  dataset: string;
  source: string;
  training_samples: number;
  limitations: string[];
  feature_count: number;
};
export type Metrics = {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  confusion_matrix: number[][];
  median_ms: number;
  p95_ms: number;
  test_samples: number;
};
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(base + path, init);
  const value = await response.json().catch(() => null);
  if (!response.ok || !value)
    throw new Error(
      typeof value?.detail === "string"
        ? value.detail
        : "Cannot reach the inference API.",
    );
  return value;
}
export async function predict(image: File | string, signal: AbortSignal) {
  const form = new FormData();
  if (typeof image === "string") {
    const res = await fetch(image, { signal });
    if (!res.ok) throw new Error("Sample unavailable.");
    form.append("file", await res.blob(), "sample.jpg");
  } else form.append("file", image);
  return api<Prediction>("/predict", { method: "POST", body: form, signal });
}
export const percent = (x: number) => (x * 100).toFixed(1) + "%";
