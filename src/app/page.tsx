"use client";

import { ChangeEvent, DragEvent, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  CheckCircle2,
  ChevronDown,
  Clock3,
  ExternalLink,
  FileText,
  FlaskConical,
  Globe2,
  History as HistoryIcon,
  Info,
  Languages,
  Library,
  Loader2,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
  type LucideIcon,
} from "lucide-react";
import {
  API_URL,
  AnalysisDetail,
  AnalysisMode,
  AnalysisSummary,
  DocumentItem,
  Health,
  LanguageOption,
  ProgressState,
  ResearchPayload,
  createAnalysis,
  deleteAnalysis,
  deleteDocument,
  getAnalysis,
  getHealth,
  getResearch,
  listAnalyses,
  listDocuments,
  uploadDocument,
  waitForAnalysis,
} from "@/lib/api";

type Tab = "analyze" | "history" | "library" | "research";

const MODES: Array<{ value: AnalysisMode; title: string; description: string; icon: LucideIcon }> = [
  { value: "local", title: "Local library", description: "Compare against your reference documents", icon: FileText },
  { value: "web", title: "Internet", description: "Search public sources for suspicious passages", icon: Globe2 },
  { value: "combined", title: "Combined", description: "Highest coverage across both sources", icon: Sparkles },
];

const LANGUAGES: Array<{ value: LanguageOption; label: string }> = [
  { value: "auto", label: "Detect automatically" },
  { value: "en", label: "English" },
  { value: "fr", label: "French" },
  { value: "ar", label: "Arabic" },
];

const COMPONENT_INFO = [
  { key: "lexical", label: "Lexical", description: "Exact word and term overlap, measured with TF-IDF cosine." },
  { key: "semantic", label: "Semantic", description: "Meaning similarity from the multilingual embedding model." },
  { key: "character", label: "Character", description: "Character n-gram and sequence overlap between passages." },
] as const;

const COMPONENT_LABELS: Record<string, string> = {
  lexical: "Lexical",
  semantic: "Semantic",
  character: "Character",
};

function pct(value?: number | null): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${Math.round(value * 100)}%`;
}

function numeric(metrics: Record<string, unknown>, key: string): number | null {
  const value = metrics[key];
  return typeof value === "number" ? value : null;
}

function trimText(value: string, max = 320): string {
  const clean = value.replace(/\s+/g, " ").trim();
  return clean.length > max ? `${clean.slice(0, max - 1)}…` : clean;
}

function formatDate(value?: string | null): string {
  if (!value) return "Unknown date";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return parsed.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function modeLabel(mode: AnalysisMode): string {
  return mode === "local" ? "Local" : mode === "web" ? "Internet" : "Combined";
}

function asDetail(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

function componentScore(components: Record<string, unknown> | undefined, name: string): number | null {
  const value = components?.[name];
  if (typeof value === "number") return value;
  if (value && typeof value === "object" && "score" in value) {
    const score = (value as { score: unknown }).score;
    if (typeof score === "number") return score;
  }
  const nested = asDetail(components?.components);
  const nestedScore = nested?.[name];
  return typeof nestedScore === "number" ? nestedScore : null;
}

function matchDetail(components: Record<string, unknown> | undefined, name: string): Record<string, unknown> | undefined {
  if (!components) return undefined;
  if (name === "character") return asDetail(components.sequence);
  return asDetail(components[name]);
}

function numberValue(record: Record<string, unknown> | undefined, key: string): number | null {
  const value = record?.[key];
  return typeof value === "number" ? value : null;
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function weightEntries(value: unknown): Array<[string, number]> {
  const group = asDetail(value);
  if (!group) return [];
  return Object.entries(group)
    .filter((entry): entry is [string, number] => typeof entry[1] === "number")
    .sort((left, right) => right[1] - left[1]);
}

function weightsFor(
  components: Record<string, unknown> | undefined,
  kind: "fixed" | "adaptive",
): Array<[string, number]> {
  return weightEntries(asDetail(components?.weights)?.[kind]);
}

function componentLabel(key: string): string {
  return COMPONENT_LABELS[key] ?? key.charAt(0).toUpperCase() + key.slice(1);
}

function average(values: number[]): number | null {
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function savedPreference<T extends string>(key: string, allowed: readonly T[], fallback: T): T {
  if (typeof window === "undefined") return fallback;
  const value = window.localStorage.getItem(key);
  return value && (allowed as readonly string[]).includes(value) ? (value as T) : fallback;
}

function DocumentMark({ size = 21 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5Z"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path d="M14 3v5h5" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" opacity="0.55" />
      <path d="M9 13h6M9 16.5h4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

function EmptyState({ icon: Icon, title, description }: { icon: LucideIcon; title: string; description: string }) {
  return (
    <div className="empty">
      <div className="empty-icon"><Icon size={20} /></div>
      <strong>{title}</strong>
      <p>{description}</p>
    </div>
  );
}

export default function Home() {
  const [text, setText] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [fileName, setFileName] = useState("");
  const [dragging, setDragging] = useState(false);
  const [mode, setMode] = useState<AnalysisMode>("combined");
  const [language, setLanguage] = useState<LanguageOption>("auto");
  const [advanced, setAdvanced] = useState("");
  const [result, setResult] = useState<AnalysisDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [progress, setProgress] = useState<ProgressState | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [online, setOnline] = useState<boolean | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [history, setHistory] = useState<AnalysisSummary[]>([]);
  const [library, setLibrary] = useState<DocumentItem[]>([]);
  const [research, setResearch] = useState<ResearchPayload | null>(null);
  const [libraryBusy, setLibraryBusy] = useState(false);
  const [tab, setTab] = useState<Tab>("analyze");

  const wordCount = useMemo(() => (text.trim() ? text.trim().split(/\s+/).length : 0), [text]);

  useEffect(() => {
    setMode(savedPreference("iris.mode", ["local", "web", "combined"] as const, "combined"));
    setLanguage(savedPreference("iris.language", ["auto", "en", "fr", "ar"] as const, "auto"));
  }, []);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 6000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    let active = true;
    getHealth()
      .then((payload) => {
        if (!active) return;
        setHealth(payload);
        setOnline(payload.status === "ok");
      })
      .catch(() => {
        if (active) setOnline(false);
      });
    listAnalyses(8)
      .then((page) => active && setHistory(page.items))
      .catch(() => undefined);
    listDocuments(12)
      .then((page) => active && setLibrary(page.items))
      .catch(() => undefined);
    getResearch()
      .then((payload) => active && setResearch(payload))
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, []);

  async function refreshData() {
    const [analyses, documents, experiments] = await Promise.allSettled([
      listAnalyses(8),
      listDocuments(12),
      getResearch(),
    ]);
    if (analyses.status === "fulfilled") setHistory(analyses.value.items);
    if (documents.status === "fulfilled") setLibrary(documents.value.items);
    if (experiments.status === "fulfilled") setResearch(experiments.value);
  }

  function chooseMode(value: AnalysisMode) {
    setMode(value);
    window.localStorage.setItem("iris.mode", value);
  }

  function chooseLanguage(value: LanguageOption) {
    setLanguage(value);
    window.localStorage.setItem("iris.language", value);
  }

  function acceptFile(selected: File) {
    setFile(selected);
    setFileName(selected.name);
    setText("");
    setError("");
    setNotice("");
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0];
    event.target.value = "";
    if (selected) acceptFile(selected);
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    const selected = event.dataTransfer.files?.[0];
    if (selected) acceptFile(selected);
  }

  function clearFile() {
    setFile(null);
    setFileName("");
  }

  function parseAdvancedOptions(): Record<string, unknown> | undefined {
    if (!advanced.trim()) return undefined;
    const parsed: unknown = JSON.parse(advanced);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Advanced options must be a JSON object.");
    }
    return parsed as Record<string, unknown>;
  }

  async function submit() {
    if (loading) return;
    if (!file && !text.trim()) {
      setError("Add a document or paste some text before starting an analysis.");
      return;
    }
    let options: Record<string, unknown> | undefined;
    try {
      options = parseAdvancedOptions();
    } catch (reason) {
      setError(reason instanceof Error ? `Advanced options: ${reason.message}` : "Advanced options are invalid JSON.");
      return;
    }
    setError("");
    setNotice("");
    setResult(null);
    setProgress(null);
    setLoading(true);
    try {
      const created = await createAnalysis({ file, text, mode, language, options });
      const detail = await waitForAnalysis(created.id, setProgress);
      setResult(detail);
      if (detail.status === "failed") setError(detail.error ?? "The analysis failed.");
      await refreshData();
      window.setTimeout(() => {
        document.getElementById("analysis-result")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 80);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to reach the analysis service.");
    } finally {
      setLoading(false);
      setProgress(null);
    }
  }

  async function openAnalysis(id: string) {
    setOpeningId(id);
    setError("");
    try {
      setResult(await getAnalysis(id));
      setTab("analyze");
      window.setTimeout(() => {
        document.getElementById("analysis-result")?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 80);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to load the analysis.");
    } finally {
      setOpeningId(null);
    }
  }

  async function removeAnalysis(item: AnalysisSummary) {
    if (!window.confirm(`Delete the analysis for "${item.filename || "pasted text"}"? This cannot be undone.`)) return;
    try {
      await deleteAnalysis(item.id);
      setHistory((items) => items.filter((entry) => entry.id !== item.id));
      if (result?.id === item.id) setResult(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to delete the analysis.");
    }
  }

  async function onLibraryUpload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.target;
    const selected = input.files?.[0];
    if (!selected) return;
    setLibraryBusy(true);
    setError("");
    setNotice("");
    try {
      await uploadDocument(selected);
      setNotice(`"${selected.name}" was added to the reference library.`);
      await refreshData();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to add the reference document.");
    } finally {
      setLibraryBusy(false);
      input.value = "";
    }
  }

  async function removeDocument(item: DocumentItem) {
    if (!window.confirm(`Remove "${item.name}" from the reference library?`)) return;
    try {
      await deleteDocument(item.id);
      setLibrary((items) => items.filter((entry) => entry.id !== item.id));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to delete the document.");
    }
  }

  const stats = result?.stats;
  const overall = stats?.overall_similarity ?? 0;
  const passageThreshold = Number(stats?.thresholds?.passage ?? 0.35);
  const candidateThreshold = Number(stats?.thresholds?.candidate ?? 0);
  const reviewSuggested = overall >= passageThreshold;
  const componentMeans = stats?.component_means ?? {};
  const allMatches = result ? result.results.flatMap((source) => source.matches) : [];
  const characterFallback = average(
    allMatches
      .map((match) => componentScore(match.components, "character"))
      .filter((value): value is number => value !== null),
  );
  const resolvedMeans: Record<string, number | null> = {
    lexical: typeof componentMeans.lexical === "number" ? componentMeans.lexical : null,
    semantic: typeof componentMeans.semantic === "number" ? componentMeans.semantic : null,
    character: typeof componentMeans.character === "number" ? componentMeans.character : characterFallback,
  };
  const meters = COMPONENT_INFO.reduce<Array<{ label: string; description: string; value: number }>>(
    (items, info) => {
      const value = resolvedMeans[info.key];
      if (typeof value === "number") items.push({ label: info.label, description: info.description, value });
      return items;
    },
    [],
  );
  const languageName = result
    ? stats?.language_name || (result.language ? result.language.toUpperCase() : "Unknown")
    : "Unknown";
  const processing = stats?.processing_ms ? `${Math.round(Number(stats.processing_ms))} ms` : "n/a";
  const totalMatches = stats?.match_count ?? allMatches.length;
  const sourceCount = stats?.source_count ?? result?.results.length ?? 0;
  const coverage = stats?.coverage ?? 0;
  const matchedCharacters = Number(stats?.matched_characters ?? 0);
  const totalCharacters = Number(stats?.total_characters ?? 0);
  const topSource = result?.results[0];
  const topWeights = weightsFor(topSource?.components, "adaptive");
  const topFixedWeights = weightsFor(topSource?.components, "fixed");
  const topMatch = topSource?.matches[0];
  const topLexical = matchDetail(topMatch?.components, "lexical");
  const topCharacter = matchDetail(topMatch?.components, "character");
  const topSemantic = matchDetail(topMatch?.components, "semantic");
  const adaptiveReasons = topMatch?.components?.adaptive?.reasons ?? [];
  const fixedReasons = topMatch?.components?.fixed?.reasons ?? [];
  const crossLingual = Boolean(topMatch?.components?.cross_lingual);
  const languagePair = String(topMatch?.components?.language_pair ?? stats?.language_pair ?? "unknown");
  const hashingFallback = (stats?.embedding_backend ?? health?.embedding_backend) === "hashing";

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark"><DocumentMark /></span>
            <span className="brand-copy">
              <strong>Iris</strong>
              <span>Multilingual similarity analysis</span>
            </span>
          </div>
          <div className="topbar-actions">
            <span className={`status ${online === null ? "waiting" : online ? "online" : "offline"}`}>
              <span className="status-dot" />
              {online === null ? "Connecting" : online ? "Engine online" : "Engine offline"}
            </span>
            <a className="ghost-link" href={`${API_URL}/docs`} target="_blank" rel="noreferrer">
              API docs <ExternalLink size={13} />
            </a>
          </div>
        </div>
      </header>

      <main className="page">
        <nav className="tabs" role="tablist" aria-label="Sections">
          <button role="tab" aria-selected={tab === "analyze"} className={tab === "analyze" ? "active" : ""} onClick={() => setTab("analyze")}>
            <Search size={15} /> Analyze
          </button>
          <button role="tab" aria-selected={tab === "history"} className={tab === "history" ? "active" : ""} onClick={() => setTab("history")}>
            <HistoryIcon size={15} /> History
            {history.length > 0 && <span className="tab-count">{history.length}</span>}
          </button>
          <button role="tab" aria-selected={tab === "library"} className={tab === "library" ? "active" : ""} onClick={() => setTab("library")}>
            <Library size={15} /> Library
            {library.length > 0 && <span className="tab-count">{library.length}</span>}
          </button>
          <button role="tab" aria-selected={tab === "research"} className={tab === "research" ? "active" : ""} onClick={() => setTab("research")}>
            <FlaskConical size={15} /> Research
          </button>
        </nav>

        {error && (
          <div className="alert error" role="alert">
            <AlertTriangle size={16} />
            <span>{error}</span>
            <button className="alert-close" onClick={() => setError("")} aria-label="Dismiss error"><X size={14} /></button>
          </div>
        )}
        {notice && (
          <div className="alert success" role="status">
            <CheckCircle2 size={16} />
            <span>{notice}</span>
            <button className="alert-close" onClick={() => setNotice("")} aria-label="Dismiss message"><X size={14} /></button>
          </div>
        )}

        {tab === "analyze" && (
          <>
            <p className="lead">
              Compare a document against your reference library, the internet, or both. Results are investigative
              signals and support human review.
            </p>

            <section className="analyze-grid">
              <div className="card">
                <div className="card-head">
                  <div>
                    <h2>Document</h2>
                    <p>Upload a file or paste text. Supported formats: PDF, DOCX, TXT, MD, CSV.</p>
                  </div>
                  {!file && text.trim() && <span className="badge">{wordCount.toLocaleString()} words</span>}
                </div>

                {file ? (
                  <div className="file-row">
                    <span className="file-icon"><FileText size={17} /></span>
                    <span className="file-copy">
                      <strong>{fileName}</strong>
                      <small>{formatBytes(file.size)}</small>
                    </span>
                    <button className="icon-btn" onClick={clearFile} aria-label="Remove file" title="Remove file">
                      <X size={15} />
                    </button>
                  </div>
                ) : (
                  <label
                    className={`dropzone ${dragging ? "dragging" : ""}`}
                    onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={onDrop}
                  >
                    <input type="file" accept=".pdf,.docx,.txt,.md,.csv" onChange={onFileChange} />
                    <Upload size={22} />
                    <strong>Drop a document here</strong>
                    <span>or click to browse</span>
                  </label>
                )}

                {!file && (
                  <>
                    <div className="divider"><span>or paste text</span></div>
                    <textarea
                      value={text}
                      onChange={(event) => setText(event.target.value)}
                      placeholder="Paste the text you want to investigate..."
                    />
                  </>
                )}
              </div>

              <div className="card settings-card">
                <div className="card-head">
                  <div>
                    <h2>Settings</h2>
                    <p>Choose where to look and which language to expect.</p>
                  </div>
                </div>

                <div className="field">
                  <span className="field-label">Search scope</span>
                  <div className="scope-list" role="radiogroup" aria-label="Search scope">
                    {MODES.map(({ value, title, description, icon: Icon }) => (
                      <button
                        key={value}
                        type="button"
                        role="radio"
                        aria-checked={mode === value}
                        className={`scope ${mode === value ? "selected" : ""}`}
                        onClick={() => chooseMode(value)}
                      >
                        <Icon size={17} />
                        <span className="scope-copy">
                          <strong>{title}</strong>
                          <small>{description}</small>
                        </span>
                        <span className={`radio ${mode === value ? "checked" : ""}`}>
                          {mode === value && <Check size={11} />}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="language">Document language</label>
                  <div className="select-wrap">
                    <Languages size={15} />
                    <select
                      id="language"
                      value={language}
                      onChange={(event) => chooseLanguage(event.target.value as LanguageOption)}
                    >
                      {LANGUAGES.map((option) => (
                        <option key={option.value} value={option.value}>{option.label}</option>
                      ))}
                    </select>
                  </div>
                </div>

                <details className="advanced">
                  <summary>Advanced options <ChevronDown size={14} className="chev" /></summary>
                  <textarea
                    rows={3}
                    value={advanced}
                    onChange={(event) => setAdvanced(event.target.value)}
                    placeholder={'Optional JSON, e.g. {"passage_threshold": 0.4}'}
                    spellCheck={false}
                  />
                  <span className="hint">Overrides candidate and passage thresholds for this run.</span>
                </details>

                <button className="btn primary" onClick={submit} disabled={loading}>
                  {loading ? <Loader2 className="spin" size={17} /> : <Search size={17} />}
                  {loading ? "Analyzing..." : "Start analysis"}
                </button>

                {loading && (
                  <div className="progress-wrap">
                    <div className="progress-label">
                      <span>{progress?.message ?? "Queued for processing..."}</span>
                      <span>{progress?.progress ?? 0}%</span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-bar" style={{ width: `${Math.min(100, progress?.progress ?? 0)}%` }} />
                    </div>
                  </div>
                )}
              </div>
            </section>

            {result && (
              <section className="card result-card" id="analysis-result">
                <div className="result-head">
                  <div>
                    <h2>Analysis result</h2>
                    <p>{result.filename || "Pasted text"} · {formatDate(result.created_at)}</p>
                  </div>
                  <span className={`tag ${reviewSuggested ? "warn" : "ok"}`}>
                    {reviewSuggested ? "Review suggested" : "Low similarity"}
                  </span>
                </div>

                <div className="stat-grid">
                  <div className="stat primary">
                    <span>Overall similarity</span>
                    <strong>{Math.round(overall * 100)}%</strong>
                  </div>
                  <div className="stat">
                    <span>Matched sources</span>
                    <strong>{result.stats?.source_count ?? result.results.length}</strong>
                  </div>
                  <div className="stat">
                    <span>Matched passages</span>
                    <strong>{totalMatches}</strong>
                  </div>
                  <div className="stat">
                    <span>Language</span>
                    <strong className="text-value">{languageName}</strong>
                  </div>
                  <div className="stat">
                    <span>Processing time</span>
                    <strong className="text-value">{processing}</strong>
                  </div>
                </div>

                <details className="why" open>
                  <summary>
                    <span className="why-title"><Info size={15} /> Why this result</span>
                    <ChevronDown size={15} className="chev" />
                  </summary>
                  <div className="why-body">
                    <p className="why-lead">
                      The overall similarity is <b>{pct(overall)}</b>, {reviewSuggested ? "at or above" : "below"} the
                      review threshold of <b>{pct(passageThreshold)}</b>. Matched evidence covers{" "}
                      <b>{pct(coverage)}</b> of the submission ({matchedCharacters.toLocaleString()} of{" "}
                      {totalCharacters.toLocaleString()} characters) across <b>{sourceCount}</b>{" "}
                      source{sourceCount === 1 ? "" : "s"} and <b>{totalMatches}</b> passage
                      {totalMatches === 1 ? "" : "s"}.
                    </p>
                    <p className="why-lead">
                      The document score combines how much of the text is covered with how confident each passage
                      match is, so a long, high-confidence overlap contributes more than a short one. Passage
                      admission requires at least <b>{pct(passageThreshold)}</b>; retrieval starts at{" "}
                      <b>{pct(candidateThreshold)}</b>.
                    </p>

                    <div className="why-grid">
                      {meters.map((meter) => {
                        const terms = stringList(topLexical?.matched_terms).slice(0, 8);
                        return (
                          <div className="why-card" key={meter.label}>
                            <div className="why-card-head"><span>{meter.label}</span><b>{pct(meter.value)}</b></div>
                            <p>{meter.description}</p>
                            <small>
                              {meter.label === "Lexical" && (terms.length > 0
                                ? <>Strongest passage shares: <b>{terms.join(", ")}</b>.</>
                                : <>Token Jaccard overlap {pct(numberValue(topLexical, "jaccard"))}.</>)}
                              {meter.label === "Character" && (
                                <>3-gram Jaccard {pct(numberValue(topCharacter, "char_ngram_jaccard"))} · sequence
                                  ratio {pct(numberValue(topCharacter, "sequence_ratio"))} · longest common
                                  subsequence {pct(numberValue(topCharacter, "lcs_ratio"))}.</>
                              )}
                              {meter.label === "Semantic" && (
                                <>Backend {typeof topSemantic?.backend === "string" ? topSemantic.backend : stats?.embedding_backend ?? "unknown"}
                                  {typeof topSemantic?.model === "string" ? ` (${topSemantic.model})` : ""}.</>
                              )}
                            </small>
                          </div>
                        );
                      })}

                      <div className="why-card">
                        <div className="why-card-head"><span>Adaptive fusion</span><b>{pct(stats?.adaptive_similarity)}</b></div>
                        <p>The gate re-weights signals using component agreement, lexical overlap, length and cross-lingual context.</p>
                        <div className="weight-list">
                          {topWeights.length > 0 ? topWeights.map(([key, value]) => (
                            <div className="weight" key={key}>
                              <span>{componentLabel(key)}</span>
                              <div className="weight-track">
                                <div className="weight-bar" style={{ width: `${Math.round(value * 100)}%` }} />
                              </div>
                              <b>{pct(value)}</b>
                            </div>
                          )) : <small>Weight details are unavailable for this result.</small>}
                        </div>
                        <small>
                          Fixed baseline {pct(stats?.fixed_similarity)}
                          {topFixedWeights.length > 0
                            ? ` (${topFixedWeights.map(([key, value]) => `${componentLabel(key)} ${pct(value)}`).join(" · ")})`
                            : ""}
                          {topSource ? " · weights shown for the strongest source" : ""}.
                        </small>
                      </div>
                    </div>

                    {(adaptiveReasons.length > 0 || fixedReasons.length > 0) && (
                      <div className="why-reasons">
                        <strong>Fusion gate reasoning</strong>
                        <ul>
                          {adaptiveReasons.map((reason, index) => <li key={`adaptive-${index}`}>{reason}</li>)}
                          {fixedReasons.map((reason, index) => <li key={`fixed-${index}`}>{reason}</li>)}
                        </ul>
                      </div>
                    )}

                    {crossLingual && (
                      <div className="chips">
                        <span className="chip">Cross-lingual pair <b>{languagePair}</b></span>
                      </div>
                    )}
                  </div>
                </details>

                <div className="sources-head">
                  <h3>Matched sources</h3>
                  <span className="badge">{result.results.length}</span>
                </div>

                {result.results.length === 0 ? (
                  <EmptyState
                    icon={ShieldCheck}
                    title="No matching sources found"
                    description="No indexed or discovered source passed the passage threshold. This does not prove originality."
                  />
                ) : (
                  <div className="sources">
                    {result.results.map((source, index) => {
                      const key = source.id ?? `${source.source_type}-${source.source_url ?? source.source_document_id ?? index}`;
                      const adaptiveWeights = weightsFor(source.components, "adaptive");
                      const dominant = adaptiveWeights[0];
                      const sourceCountValue = source.match_count ?? source.matches.length;
                      const sourceCharacters = Math.round((source.coverage ?? 0) * totalCharacters);
                      const sourceCrossLingual = Boolean(source.matches[0]?.components?.cross_lingual);
                      return (
                        <details className="source" key={key}>
                          <summary>
                            <span className="source-icon">
                              {source.source_type === "internet" ? <Globe2 size={16} /> : <Library size={16} />}
                            </span>
                            <span className="source-title">
                              <strong>{source.source_title || source.source_url || "Reference document"}</strong>
                              <small>{source.source_url || "Reference library"}</small>
                            </span>
                            <span className="score-badge">{pct(source.score_adaptive)}</span>
                            <ChevronDown size={15} className="chev" />
                          </summary>
                          <div className="source-body">
                            <div className="source-meta">
                              <span><b>{sourceCountValue}</b> matched passages</span>
                              <span>Coverage <b>{pct(source.coverage)}</b></span>
                              <span>Fixed <b>{pct(source.score_fixed)}</b></span>
                              {source.source_url && (
                                <a href={source.source_url} target="_blank" rel="noreferrer">
                                  Open source <ExternalLink size={12} />
                                </a>
                              )}
                            </div>
                            <p className="source-why">
                              <strong>Why flagged:</strong> {sourceCountValue} passage{sourceCountValue === 1 ? "" : "s"}{" "}
                              covering {pct(source.coverage)} of the submission ({sourceCharacters.toLocaleString()}{" "}
                              characters). Adaptive fusion scored this source {pct(source.score_adaptive)}
                              {adaptiveWeights.length > 0 && (
                                <> by weighting {adaptiveWeights.map(([id, value]) => `${componentLabel(id)} ${pct(value)}`).join(", ")}
                                  {dominant && `, making ${componentLabel(dominant[0])} the dominant signal`}</>
                              )}.
                              {sourceCrossLingual && " The passages were compared across languages."}
                            </p>

                            {source.matches.map((match, matchIndex) => {
                              const lexical = matchDetail(match.components, "lexical");
                              const character = matchDetail(match.components, "character");
                              const semantic = matchDetail(match.components, "semantic");
                              const adaptive = asDetail(match.components?.adaptive);
                              const fixed = asDetail(match.components?.fixed);
                              const reasons = stringList(adaptive?.reasons);
                              const matchWeights = weightEntries(adaptive?.weights);
                              const terms = stringList(lexical?.matched_terms);
                              return (
                                <div className="match" key={match.id ?? `${key}-${matchIndex}`}>
                                  <div className="match-meta">
                                    <span>Passage {matchIndex + 1}</span>
                                    <span>Submitted chars {match.submitted_start}–{match.submitted_end}</span>
                                    <span>
                                      Source chars {match.source_start}–{match.source_end}
                                      {match.source_page ? ` · page ${match.source_page}` : ""}
                                    </span>
                                  </div>
                                  <p className="match-label">Submitted evidence</p>
                                  <p className="match-text"><mark>{trimText(match.submitted_text)}</mark></p>
                                  <p className="match-label">Source evidence</p>
                                  <p className="match-text source-text">{trimText(match.source_text)}</p>
                                  <div className="chips">
                                    <span className="chip">Lexical <b>{pct(componentScore(match.components, "lexical"))}</b></span>
                                    <span className="chip">Semantic <b>{pct(componentScore(match.components, "semantic"))}</b></span>
                                    <span className="chip">Character <b>{pct(componentScore(match.components, "character"))}</b></span>
                                    <span className="chip">Adaptive <b>{pct(match.score_adaptive)}</b></span>
                                  </div>

                                  <details className="match-details">
                                    <summary>Technical evidence <ChevronDown size={13} className="chev" /></summary>
                                    <div className="match-details-body">
                                      <div className="detail-row">
                                        <span className="detail-key">Lexical</span>
                                        <span>
                                          TF-IDF cosine {pct(numberValue(lexical, "score"))} · token Jaccard{" "}
                                          {pct(numberValue(lexical, "jaccard"))} · overlap{" "}
                                          {pct(numberValue(lexical, "overlap"))}
                                          {terms.length > 0 ? <> · shared terms: <b>{terms.join(", ")}</b></> : " · no shared surface terms"}.
                                        </span>
                                      </div>
                                      <div className="detail-row">
                                        <span className="detail-key">Character</span>
                                        <span>
                                          3-gram Jaccard {pct(numberValue(character, "char_ngram_jaccard"))} · sequence
                                          ratio {pct(numberValue(character, "sequence_ratio"))} · LCS{" "}
                                          {pct(numberValue(character, "lcs_ratio"))}.
                                        </span>
                                      </div>
                                      <div className="detail-row">
                                        <span className="detail-key">Semantic</span>
                                        <span>
                                          {pct(numberValue(semantic, "score"))} via{" "}
                                          {typeof semantic?.backend === "string" ? semantic.backend : stats?.embedding_backend ?? "unknown"}
                                          {typeof semantic?.model === "string" ? ` (${semantic.model})` : ""}.
                                        </span>
                                      </div>
                                      <div className="detail-row">
                                        <span className="detail-key">Adaptive</span>
                                        <span>
                                          {reasons.length > 0 ? reasons.join(" ") : "Gate reasons unavailable."}
                                          {matchWeights.length > 0 && (
                                            <> Weights: {matchWeights.map(([id, value]) => `${componentLabel(id)} ${pct(value)}`).join(", ")}.</>
                                          )}
                                        </span>
                                      </div>
                                      <div className="detail-row">
                                        <span className="detail-key">Fixed</span>
                                        <span>
                                          Score {pct(numberValue(fixed, "score"))}
                                          {stringList(fixed?.reasons).length > 0 ? ` · ${stringList(fixed?.reasons).join(" ")}` : "."}
                                        </span>
                                      </div>
                                      <div className="detail-row">
                                        <span className="detail-key">Language</span>
                                        <span>
                                          Pair {String(match.components?.language_pair ?? languagePair)}
                                          {match.components?.cross_lingual ? " · cross-lingual comparison" : " · same-language comparison"}.
                                        </span>
                                      </div>
                                    </div>
                                  </details>
                                </div>
                              );
                            })}
                          </div>
                        </details>
                      );
                    })}
                  </div>
                )}

                <div className="note">
                  <AlertTriangle size={15} />
                  <span>{(result.stats?.limitations ?? ["Only indexed or discovered sources were checked."]).join(" ")}</span>
                </div>
                <div className="engine-line">
                  <ShieldCheck size={14} />
                  <span>
                    Engine {result.stats?.embedding_backend ?? health?.embedding_backend ?? "unknown"} ·
                    model {result.stats?.embedding_model ?? health?.embedding_model ?? "unknown"} ·
                    search {result.stats?.search_provider ?? health?.search_provider ?? "none"}
                  </span>
                </div>
                <p className="disclaimer">
                  Similarity is an investigative signal, not a confirmed plagiarism finding. Review the evidence and
                  context before making a decision.
                </p>
              </section>
            )}
          </>
        )}

        {tab === "history" && (
          <section className="card">
            <div className="card-head">
              <div>
                <h2>Recent analyses</h2>
                <p>Open a previous result or remove it from the database.</p>
              </div>
            </div>
            {history.length === 0 ? (
              <EmptyState
                icon={Clock3}
                title="No analyses yet"
                description="Submit a document in the Analyze tab to create your first analysis record."
              />
            ) : (
              <div className="table">
                <div className="table-head history-grid">
                  <span>Document</span><span>Date</span><span>Scope</span><span>Similarity</span><span />
                </div>
                {history.map((item) => (
                  <div className="row history-grid" key={item.id}>
                    <div className="cell-doc">
                      <strong>{item.filename || "Pasted text"}</strong>
                      <small>
                        {item.status === "completed"
                          ? `${item.stats?.source_count ?? 0} sources · ${item.stats?.match_count ?? 0} matches`
                          : item.status}
                      </small>
                    </div>
                    <span className="cell-meta" data-label="Date">{formatDate(item.created_at)}</span>
                    <span className="cell-meta" data-label="Scope">{modeLabel(item.mode)}</span>
                    <span className="sim" data-label="Similarity">
                      {item.status === "completed" ? pct(item.stats?.overall_similarity) : "—"}
                    </span>
                    <div className="row-actions">
                      <button
                        className="icon-btn"
                        title="Open analysis"
                        aria-label="Open analysis"
                        onClick={() => openAnalysis(item.id)}
                        disabled={openingId === item.id}
                      >
                        {openingId === item.id ? <Loader2 className="spin" size={14} /> : <ArrowUpRight size={15} />}
                      </button>
                      <button
                        className="icon-btn danger"
                        title="Delete analysis"
                        aria-label="Delete analysis"
                        onClick={() => removeAnalysis(item)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {tab === "library" && (
          <section className="card">
            <div className="card-head">
              <div>
                <h2>Reference library</h2>
                <p>Documents stored here are used as comparison sources for local analyses.</p>
              </div>
              <span className="badge">{library.length} documents</span>
            </div>

            <label className={`dropzone compact ${libraryBusy ? "busy" : ""}`}>
              <input type="file" accept=".pdf,.docx,.txt,.md,.csv" onChange={onLibraryUpload} disabled={libraryBusy} />
              {libraryBusy ? <Loader2 className="spin" size={20} /> : <Upload size={20} />}
              <span className="dropzone-text">
                <strong>{libraryBusy ? "Indexing document..." : "Add a reference document"}</strong>
                <span>PDF, DOCX, TXT · stored locally with embeddings</span>
              </span>
            </label>

            {library.length === 0 ? (
              <EmptyState
                icon={Library}
                title="The library is empty"
                description="Add reference documents so local analyses have sources to compare against."
              />
            ) : (
              <div className="table">
                <div className="table-head library-grid">
                  <span>Document</span><span>Language</span><span>Chunks</span><span>Added</span><span />
                </div>
                {library.map((item) => (
                  <div className="row library-grid" key={item.id}>
                    <div className="cell-doc">
                      <strong>{item.name}</strong>
                      <small>{item.original_filename || item.name} · {item.char_count.toLocaleString()} characters</small>
                    </div>
                    <span className="cell-meta" data-label="Language">{(item.language ?? "auto").toUpperCase()}</span>
                    <span className="cell-meta" data-label="Chunks">{item.chunk_count}</span>
                    <span className="cell-meta" data-label="Added">{formatDate(item.created_at)}</span>
                    <div className="row-actions">
                      <button
                        className="icon-btn danger"
                        title="Remove from library"
                        aria-label="Remove from library"
                        onClick={() => removeDocument(item)}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {tab === "research" && (
          <section className="card">
            <div className="card-head">
              <div>
                <h2>Research evaluation</h2>
                <p>Metrics are read only from completed, uploaded experiments.</p>
              </div>
              <span className="badge">{research?.available ? "Completed experiment" : "No experiment"}</span>
            </div>

            {research?.available ? (
              <>
                <div className="table-scroll">
                  <div className="table research-table">
                    <div className="table-head research-grid">
                      <span>Method</span><span>Description</span><span>F1</span><span>Precision</span><span>Recall</span><span>ROC-AUC</span>
                    </div>
                    {Object.entries(research.methods).map(([method, entry]) => {
                      const metrics = entry.metrics ?? {};
                      return (
                        <div className="row research-grid" key={method}>
                          <strong className="method-name">{method}</strong>
                          <span className="cell-meta">{String(metrics.label ?? method)}</span>
                          <span className="metric-value">{pct(numeric(metrics, "f1"))}</span>
                          <span className="metric-value">{pct(numeric(metrics, "precision"))}</span>
                          <span className="metric-value">{pct(numeric(metrics, "recall"))}</span>
                          <span className="metric-value">{pct(numeric(metrics, "roc_auc"))}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
                <div className="note">
                  <AlertTriangle size={15} />
                  <span>
                    {Array.isArray(research.notes) && research.notes.length > 0
                      ? research.notes.join(" ")
                      : "Metrics are read only from completed uploaded experiments. No dataset result is fabricated or implied when an experiment has not run."}
                  </span>
                </div>
              </>
            ) : (
              <EmptyState
                icon={FlaskConical}
                title="No experiment results"
                description={research?.message ?? "Run an experiment through the research API or CLI after uploading a labelled dataset."}
              />
            )}
          </section>
        )}

        <footer className="footer">
          <span>Iris · Adaptive multilingual hybrid similarity fusion</span>
          <span>
            {health
              ? `${health.embedding_backend} embeddings · ${health.search_provider === "none" ? "no web provider" : health.search_provider}`
              : "Connecting to engine..."}
          </span>
        </footer>
      </main>
    </div>
  );
}
