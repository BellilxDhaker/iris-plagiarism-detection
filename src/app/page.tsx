"use client";

import { ChangeEvent, useMemo, useState } from "react";
import { AlertTriangle, ArrowUpRight, CheckCircle2, FileText, Globe2, Loader2, Search, ShieldCheck, Sparkles, Upload, X } from "lucide-react";

type Mode = "local" | "web" | "combined";
type Result = {
  overall_score: number;
  risk_level: string;
  language: string;
  evidence: Array<{ source: string; score: number; passage: string; location: string }>;
  limitations: string[];
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function Home() {
  const [text, setText] = useState("");
  const [fileName, setFileName] = useState("");
  const [mode, setMode] = useState<Mode>("combined");
  const [result, setResult] = useState<Result | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const wordCount = useMemo(() => text.trim() ? text.trim().split(/\s+/).length : 0, [text]);

  async function submit() {
    if (!text.trim()) {
      setError("Add text or upload a document before starting an analysis.");
      return;
    }
    setError("");
    setLoading(true);
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/api/v1/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, mode })
      });
      if (!response.ok) throw new Error("The analysis service returned an error.");
      setResult(await response.json() as Result);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to reach the analysis service.");
    } finally {
      setLoading(false);
    }
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => setText(String(reader.result ?? ""));
    reader.onerror = () => setError("The selected file could not be read.");
    reader.readAsText(file);
  }

  return (
    <main className="shell">
      <nav className="nav">
        <div className="brand"><span className="brand-mark"><Sparkles size={16} /></span><span>IRIS</span><small>RESEARCH LAB</small></div>
        <div className="nav-status"><span className="status-dot" /> Analysis engine online</div>
      </nav>

      <section className="hero">
        <div className="eyebrow"><ShieldCheck size={15} /> ADAPTIVE MULTILINGUAL ANALYSIS</div>
        <h1>See the <em>origin</em><br />behind every sentence.</h1>
        <p>Hybrid similarity fusion for direct, modified, paraphrased, and cross-lingual source discovery.</p>
        <div className="language-pills"><span>EN</span><span>FR</span><span>AR</span><span className="muted">+ more via models</span></div>
      </section>

      <section className="workspace">
        <div className="input-card card">
          <div className="card-header"><div><span className="step">01</span><h2>Submit a document</h2></div><span className="word-count">{wordCount.toLocaleString()} words</span></div>
          <label className="dropzone">
            <input type="file" accept=".txt,.md,.csv" onChange={onFileChange} />
            <Upload size={23} />
            <strong>{fileName || "Drop a document here"}</strong>
            <span>or click to browse · TXT, MD, CSV</span>
          </label>
          <div className="or"><span>OR PASTE TEXT</span></div>
          <textarea value={text} onChange={(event) => setText(event.target.value)} placeholder="Paste the text you want to investigate..." />
          {fileName && <button className="file-chip" onClick={() => { setFileName(""); setText(""); }}><FileText size={14} /> {fileName} <X size={14} /></button>}
        </div>

        <div className="settings-card card">
          <div className="card-header"><div><span className="step">02</span><h2>Choose a search scope</h2></div></div>
          <div className="mode-list">
            {([
              ["local", "Local corpus", "Compare against your reference database", FileText],
              ["web", "Internet discovery", "Find public sources for suspicious passages", Globe2],
              ["combined", "Combined analysis", "Highest coverage across both sources", Sparkles]
            ] as const).map(([value, title, description, Icon]) => (
              <button key={value} className={`mode-option ${mode === value ? "selected" : ""}`} onClick={() => setMode(value)}>
                <Icon size={18} /><span><strong>{title}</strong><small>{description}</small></span>{mode === value && <CheckCircle2 size={17} className="check" />}
              </button>
            ))}
          </div>
          <button className="analyze-button" onClick={submit} disabled={loading}>{loading ? <Loader2 className="spin" size={18} /> : <Search size={18} />}{loading ? "Analyzing..." : "Start analysis"}<ArrowUpRight size={17} /></button>
          {error && <div className="error"><AlertTriangle size={16} /> {error}</div>}
        </div>
      </section>

      {result && <section className="results card">
        <div className="card-header"><div><span className="step">03</span><h2>Analysis signal</h2></div><span className={`risk ${result.risk_level.toLowerCase()}`}>{result.risk_level} risk</span></div>
        <div className="score-row"><div className="score">{Math.round(result.overall_score * 100)}<small>%</small><span>hybrid similarity</span></div><div className="result-copy"><strong>Detected language: {result.language}</strong><p>Similarity is an investigative signal, not a confirmed plagiarism finding. Review the evidence and context before making a decision.</p></div></div>
        <div className="evidence-grid">{result.evidence.map((item) => <article className="evidence" key={`${item.source}-${item.location}`}><div className="evidence-top"><Globe2 size={15} /><strong>{item.source}</strong><b>{Math.round(item.score * 100)}%</b></div><p>“{item.passage}”</p><small>{item.location}</small></article>)}</div>
        <div className="limitations"><AlertTriangle size={15} /><span>{result.limitations.join(" ")}</span></div>
      </section>}

      <footer><span>IRIS / ADAPTIVE MULTILINGUAL HYBRID SIMILARITY FUSION</span><span>v0.1 · RESEARCH BUILD</span></footer>
    </main>
  );
}
