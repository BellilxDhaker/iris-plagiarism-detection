export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type AnalysisMode = "local" | "web" | "combined";
export type LanguageOption = "auto" | "en" | "fr" | "ar";
export type AnalysisStatus = "pending" | "processing" | "completed" | "failed";

export interface Health {
  status: string;
  service: string;
  version: string;
  database: string;
  embedding_backend: string;
  embedding_model: string;
  search_provider: string;
  web_search_configured: boolean;
}

export interface ComponentDetail {
  score: number | null;
  [key: string]: unknown;
}

export interface FusionDetail {
  score: number;
  weights: Record<string, number>;
  method: string;
  features?: Record<string, number>;
  reasons?: string[];
  missing_components?: string[];
}

export interface MatchComponents {
  components?: Record<string, number | null>;
  lexical?: ComponentDetail;
  sequence?: ComponentDetail;
  semantic?: ComponentDetail;
  fixed?: FusionDetail;
  adaptive?: FusionDetail;
  language_pair?: string;
  cross_lingual?: boolean;
  [key: string]: unknown;
}

export interface MatchEvidence {
  id?: string;
  result_id?: string;
  submitted_start: number;
  submitted_end: number;
  submitted_text: string;
  source_start: number;
  source_end: number;
  source_text: string;
  source_page?: number | null;
  language_a?: string | null;
  language_b?: string | null;
  score_fixed: number;
  score_adaptive: number;
  components: MatchComponents;
}

export interface SourceResult {
  id?: string;
  source_type: "local" | "internet";
  source_document_id?: string | null;
  source_url?: string | null;
  source_title?: string | null;
  source_language?: string | null;
  score_fixed: number;
  score_adaptive: number;
  coverage?: number;
  match_count?: number;
  components?: Record<string, unknown>;
  matches: MatchEvidence[];
}

export interface AnalysisStats {
  overall_similarity?: number;
  coverage?: number;
  match_count?: number;
  source_count?: number;
  fixed_similarity?: number;
  adaptive_similarity?: number;
  component_means?: Record<string, number | null>;
  processing_ms?: number;
  embedding_backend?: string;
  embedding_model?: string;
  search_provider?: string;
  thresholds?: Record<string, number>;
  limitations?: string[];
  language?: string | null;
  language_name?: string | null;
  [key: string]: unknown;
}

export interface AnalysisDetail {
  id: string;
  document_id?: string | null;
  filename?: string | null;
  mode: AnalysisMode;
  requested_language?: string | null;
  language?: string | null;
  status: AnalysisStatus;
  progress: number;
  message?: string | null;
  error?: string | null;
  options?: Record<string, unknown>;
  stats: AnalysisStats;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  results: SourceResult[];
}

export interface AnalysisSummary {
  id: string;
  document_id?: string | null;
  filename?: string | null;
  mode: AnalysisMode;
  language?: string | null;
  status: AnalysisStatus;
  progress: number;
  message?: string | null;
  error?: string | null;
  created_at: string;
  finished_at?: string | null;
  stats: AnalysisStats;
}

export interface ProgressState {
  id: string;
  status: AnalysisStatus;
  progress: number;
  message?: string | null;
  error?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface DocumentItem {
  id: string;
  name: string;
  original_filename?: string | null;
  mime_type?: string | null;
  size_bytes: number;
  language?: string | null;
  page_count?: number | null;
  char_count: number;
  chunk_count: number;
  created_at: string;
  updated_at: string;
  text_preview?: string;
  metadata?: Record<string, unknown>;
}

export interface Paginated<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface ResearchMethod {
  dataset?: string | null;
  language?: string | null;
  scenario?: string | null;
  metrics: Record<string, unknown>;
  created_at?: string;
}

export interface ResearchPayload {
  available: boolean;
  message: string | null;
  experiments: Array<Record<string, unknown>>;
  experiment_total: number;
  selected_experiment_id?: string | null;
  methods: Record<string, ResearchMethod>;
  by_language: Array<Record<string, unknown>>;
  by_scenario: Array<Record<string, unknown>>;
  ablation: Array<Record<string, unknown>>;
  efficiency: Record<string, unknown>;
  dataset?: Record<string, unknown>;
  config?: Record<string, unknown>;
  thresholds?: Record<string, unknown>;
  notes?: string[];
}

export interface CreatedAnalysis {
  id: string;
  status: AnalysisStatus;
  progress: number;
  document_id: string;
  filename: string;
  mode: AnalysisMode;
  language?: string | null;
  duplicate_document: boolean;
  message: string;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    if (typeof payload?.detail === "string") return payload.detail;
    if (Array.isArray(payload?.detail)) {
      return payload.detail.map((item: unknown) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object" && "msg" in item) return String((item as { msg: unknown }).msg);
        return JSON.stringify(item);
      }).join("; ");
    }
  } catch {
    // response was not JSON
  }
  return `Request failed with status ${response.status}.`;
}

async function getJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  } catch {
    throw new Error("Unable to reach the analysis service. Is the backend running on " + API_URL + "?");
  }
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as T;
}

export function getHealth(): Promise<Health> {
  return getJson<Health>("/api/health");
}

export interface CreateAnalysisInput {
  file?: File | null;
  text?: string;
  mode: AnalysisMode;
  language: LanguageOption;
  options?: Record<string, unknown>;
}

export async function createAnalysis(input: CreateAnalysisInput): Promise<CreatedAnalysis> {
  const form = new FormData();
  if (input.file) {
    form.append("file", input.file, input.file.name);
  } else {
    form.append("text", input.text ?? "");
  }
  form.append("mode", input.mode);
  form.append("language", input.language);
  if (input.options && Object.keys(input.options).length > 0) {
    form.append("options", JSON.stringify(input.options));
  }
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/analysis`, { method: "POST", body: form });
  } catch {
    throw new Error("Unable to reach the analysis service. Is the backend running on " + API_URL + "?");
  }
  if (!response.ok) throw new Error(await errorMessage(response));
  return (await response.json()) as CreatedAnalysis;
}

export function getAnalysis(id: string): Promise<AnalysisDetail> {
  return getJson<AnalysisDetail>(`/api/analysis/${id}`);
}

export function getAnalysisProgress(id: string): Promise<ProgressState> {
  return getJson<ProgressState>(`/api/analysis/${id}/progress`);
}

export function listAnalyses(limit = 7): Promise<Paginated<AnalysisSummary>> {
  return getJson<Paginated<AnalysisSummary>>(`/api/analysis?limit=${limit}&offset=0`);
}

export async function deleteAnalysis(id: string): Promise<void> {
  const response = await fetch(`${API_URL}/api/analysis/${id}`, { method: "DELETE" });
  if (!response.ok) throw new Error(await errorMessage(response));
}

export function listDocuments(limit = 12): Promise<Paginated<DocumentItem>> {
  return getJson<Paginated<DocumentItem>>(`/api/documents?limit=${limit}&offset=0`);
}

export async function uploadDocument(file: File, language: LanguageOption = "auto"): Promise<DocumentItem> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("language", language);
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/documents`, { method: "POST", body: form });
  } catch {
    throw new Error("Unable to reach the analysis service.");
  }
  if (!response.ok) throw new Error(await errorMessage(response));
  const payload = (await response.json()) as { document: DocumentItem };
  return payload.document;
}

export async function deleteDocument(id: string): Promise<void> {
  const response = await fetch(`${API_URL}/api/documents/${id}`, { method: "DELETE" });
  if (!response.ok) throw new Error(await errorMessage(response));
}

export function getResearch(): Promise<ResearchPayload> {
  return getJson<ResearchPayload>("/api/research/metrics");
}

export async function waitForAnalysis(
  id: string,
  onProgress?: (progress: ProgressState) => void,
  intervalMs = 1000,
): Promise<AnalysisDetail> {
  const terminal = new Set<AnalysisStatus>(["completed", "failed"]);
  for (let attempt = 0; attempt < 600; attempt += 1) {
    const progress = await getAnalysisProgress(id);
    onProgress?.(progress);
    if (terminal.has(progress.status)) {
      return getAnalysis(id);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error("Analysis did not finish within the expected time. Check the history page later.");
}
