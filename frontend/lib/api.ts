// Клиент API бэкенда. Все адреса относительные: в разработке их проксирует
// `next dev`, в сборке фронт и API живут на одном порту.

export type Morph = { neg?: boolean; adam?: boolean } | null;

export type Example = {
  tokens: string[];
  labels: string[];
  morph?: Morph[] | null;
};

export type DatasetRow = Example & { index: number };

export type Token = {
  word: string;
  gloss: string;
  kind: "word" | "number" | "foreign";
  source?: string;
  score?: number;
  neg?: boolean;
  neg_score?: number;
  adam?: boolean;
  adam_score?: number;
};

export type AlignmentItem = { gloss: string; word: string };

export type GlossedSentence = {
  text: string;
  gloss: string;
  alignment: AlignmentItem[];
  tokens: Token[];
};

export type DatasetStats = {
  examples: number;
  words: number;
  glosses: number;
  o_words: number;
  neg_words: number;
  adam_words: number;
  fingerprint: string;
};

export type EvalMetrics = {
  acc: number;
  acc_glosses: number;
  neg_f1: number | null;
  adam_f1: number | null;
};

export type TrainMetrics = {
  trained_at: string;
  duration_s: number;
  device: string;
  base_model: string;
  examples: number;
  glosses: number;
  holdout_examples: number;
  epochs: number;
  holdout: EvalMetrics | null;
  dataset_fingerprint: string;
};

export type ModelInfo = {
  trained: boolean;
  device: string;
  base_model: string;
  num_labels?: number;
  metrics?: TrainMetrics | null;
  dataset_changed: boolean;
};

export type TrainStatus = {
  running: boolean;
  stopping?: boolean;
  phase?: "start" | "prepare" | "search" | "final" | "save" | "done" | "stopped" | "failed";
  started_at?: number;
  finished_at?: number;
  epoch?: number;
  epochs?: number;
  step?: number;
  steps?: number;
  history?: (EvalMetrics & { epoch: number })[];
  metrics?: TrainMetrics | null;
  error?: string;
  log: string[];
};

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      ...init,
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    });
  } catch {
    throw new ApiError("Сервер недоступен — запущен ли бэкенд (make dev)?", 0);
  }
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    const detail = data?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: { msg?: string }) => d.msg).join("; ")
          : `Ошибка ${res.status}`;
    throw new ApiError(message, res.status);
  }
  return data as T;
}

const json = (body: unknown) => JSON.stringify(body);

export const api = {
  gloss: (text: string) =>
    request<{ sentences: GlossedSentence[] }>("/api/gloss", { method: "POST", body: json({ text }) }),
  compose: (tokens: Token[], question: boolean) =>
    request<{ gloss: string; alignment: AlignmentItem[] }>("/api/compose", {
      method: "POST",
      body: json({ tokens, question }),
    }),

  search: (params: { q?: string; gloss?: string; offset?: number; limit?: number }) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") qs.set(k, String(v));
    return request<{ total: number; items: DatasetRow[] }>(`/api/dataset?${qs}`);
  },
  stats: () => request<DatasetStats>("/api/dataset/stats"),
  add: (ex: Example) =>
    request<{ index: number; duplicate: boolean; total: number }>("/api/dataset", {
      method: "POST",
      body: json(ex),
    }),
  update: (index: number, ex: Example) =>
    request<{ index: number }>(`/api/dataset/${index}`, { method: "PUT", body: json(ex) }),
  remove: (index: number) => request<{ total: number }>(`/api/dataset/${index}`, { method: "DELETE" }),
  glosses: (q: string, limit = 30) =>
    request<{ gloss: string; count: number }[]>(
      `/api/glosses?${new URLSearchParams({ q, limit: String(limit) })}`,
    ),

  model: () => request<ModelInfo>("/api/model"),
  trainStatus: () => request<TrainStatus>("/api/train"),
  train: (epochs: number) => request<TrainStatus>("/api/train", { method: "POST", body: json({ epochs }) }),
  stopTrain: () => request<TrainStatus>("/api/train", { method: "DELETE" }),
};

/** Слово с жестом или без: «O» — дактиль, «служебный_*» — категория (имя, город). */
export function labelKind(label: string): "o" | "category" | "drop" | "gloss" {
  if (label === "O") return "o";
  const low = label.toLocaleLowerCase("ru");
  if (low.startsWith("служебн")) return "category";
  if (low === "удалить" || low === "мен_и") return "drop";
  return "gloss";
}

export function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
}
