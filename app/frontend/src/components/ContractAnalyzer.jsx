import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookmarkCheck,
  CalendarClock,
  ChevronDown,
  ChevronRight,
  Clock,
  Download,
  FileText,
  FlaskConical,
  HelpCircle,
  Landmark,
  Plus,
  Scale,
  Shield,
  ShieldAlert,
  Upload,
} from "lucide-react";
import { analyzeContract, uploadContractFile } from "../api";
import { CATEGORY_DESCRIPTIONS, RULE_META } from "../constants";

const MAX_CHARS = 250_000;
const MAX_UPLOAD_BYTES = 250_000;
const DISCLAIMER_TEXT = "Informational flags only — not legal advice.";

const DURATION_HIGHLIGHT_RE =
  /\b(?:(?:one\s+hundred\s+(?:twenty|eighty)|forty[\s-]+five|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|sixty|ninety)\s*(?:\(\s*\d{1,3}\s*\))?|\d{1,3})\s*(?:calendar\s+|business\s+|working\s+)?(?:days?|months?|years?)\b/gi;

function escapeRegex(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderHighlightedClauseText(text, facts) {
  const literals = [
    ...(facts?.governing_laws || []),
    ...(facts?.liability_caps || []),
  ].filter(Boolean);

  const parts = [];
  if (literals.length > 0) {
    parts.push(...literals.map(escapeRegex));
  }
  if (
    (facts?.termination_notice_days?.length || 0) > 0 ||
    (facts?.renewal_notice_days?.length || 0) > 0
  ) {
    parts.push(DURATION_HIGHLIGHT_RE.source);
  }
  if (parts.length === 0) return text;

  const combined = new RegExp(`(${parts.join("|")})`, "gi");
  const segments = text.split(combined);
  if (segments.length <= 1) return text;

  return segments.map((seg, i) =>
    i % 2 === 1 ? (
      <mark
        key={i}
        className="rounded bg-amber-100 px-1 py-0.5 text-slate-950 font-medium"
        title="Extracted fact evidence"
      >
        {seg}
      </mark>
    ) : (
      <React.Fragment key={i}>{seg}</React.Fragment>
    )
  );
}

function downloadTextFile(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function buildMarkdownReport(res) {
  const lines = [
    "# Legal Document Reasoning Audit Report",
    "",
    `> **Notice:** ${res.disclaimer || DISCLAIMER_TEXT}`,
    `> ${res.segmentation_note}`,
    "",
    `- **Model:** ${res.model} (${res.mode})`,
    `- **Clauses Analyzed:** ${res.summary.total_clauses}`,
    `- **Matched Clauses:** ${res.summary.flagged_clauses}`,
    `- **Fired Flags:** ${res.summary.total_flags}`,
    "",
    "## Key Terms Extracted",
    `- Termination Notice: ${res.facts.termination_notice_days.map((d) => `${d} days`).join(", ") || "Not found"}`,
    `- Renewal Notice: ${res.facts.renewal_notice_days.map((d) => `${d} days`).join(", ") || "Not found"}`,
    `- Governing Law: ${res.facts.governing_laws.join(", ") || "Not found"}`,
    `- Liability Cap: ${res.facts.liability_caps.join("; ") || "Not found"}`,
    "",
    "## Triggered Rules & Explanations",
  ];
  if (res.flags.length === 0) {
    lines.push("No flag — no rules fired for this contract.");
  } else {
    for (const f of res.flags) {
      const meta = RULE_META[f.rule_id];
      const badge = meta?.severity === "review" ? "Review recommended" : "Informational";
      lines.push(
        `\n### [${f.rule_id}] ${meta ? meta.title : f.flag_name} (${badge} · Pass ${f.iteration})`,
        `- **Explanation:** ${meta ? meta.plainWhy : f.message}`,
        `- **Supporting Clauses:** ${f.clause_numbers.length ? f.clause_numbers.join(", ") : "N/A (absence rule)"}`,
        `- **Facts Used:** ${f.facts_used.join("; ")}`,
        `- **Notice:** ${f.disclaimer || DISCLAIMER_TEXT}`
      );
    }
  }
  lines.push("", `---`, `*${DISCLAIMER_TEXT}*`);
  return lines.join("\n") + "\n";
}

function buildJsonExport(res) {
  return JSON.stringify(
    {
      notice: res.disclaimer || DISCLAIMER_TEXT,
      ...res,
    },
    null,
    2
  );
}

function Toggle({ checked, disabled, onChange, label }) {
  return (
    <label
      className={`inline-flex items-center gap-2.5 text-sm select-none ${
        disabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"
      }`}
    >
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => !disabled && onChange(!checked)}
        className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors ${
          checked ? "bg-slate-900" : "bg-slate-400"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
            checked ? "translate-x-4" : "translate-x-1"
          }`}
        />
      </button>
      <span className="font-medium text-slate-800">{label}</span>
    </label>
  );
}

export default function ContractAnalyzer({
  samples,
  swiplAvailable,
  onSendToPlayground,
  onOpenGuide,
}) {
  const [inputMode, setInputMode] = useState("upload"); // "upload" | "paste"
  const [dragActive, setDragActive] = useState(false);
  const [text, setText] = useState("");
  const [sourceLabel, setSourceLabel] = useState("");
  const [model, setModel] = useState("mlp");
  const [useHeadings, setUseHeadings] = useState(false);
  const [checkProlog, setCheckProlog] = useState(Boolean(swiplAvailable));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  // 2-pane result view state
  const [filterCat, setFilterCat] = useState("ALL");
  const [activeClauseId, setActiveClauseId] = useState(null);
  const [highlightedClauseId, setHighlightedClauseId] = useState(null);
  const [rightTab, setRightTab] = useState("findings"); // "findings" | "trace"
  const [expandedRuleId, setExpandedRuleId] = useState(null);
  const [openRuleTraces, setOpenRuleTraces] = useState({});

  const fileInputRef = useRef(null);
  const clauseRefs = useRef({});

  function sortFlagsReviewFirst(flags) {
    return [...flags].sort((a, b) => {
      const aRev = (RULE_META[a.rule_id]?.severity || "info") === "review" ? 0 : 1;
      const bRev = (RULE_META[b.rule_id]?.severity || "info") === "review" ? 0 : 1;
      return aRev - bRev;
    });
  }

  function initResultView(data, label) {
    const sortedFlags = sortFlagsReviewFirst(data.flags || []);
    setResult({ ...data, flags: sortedFlags });
    setSourceLabel(label);
    setFilterCat("ALL");
    const firstMatched =
      data.clauses.find((c) => c.predicted_categories.length > 0) || data.clauses[0];
    setActiveClauseId(firstMatched ? firstMatched.clause_id : null);
    setHighlightedClauseId(null);
    setExpandedRuleId(sortedFlags[0] ? sortedFlags[0].rule_id : null);
    setOpenRuleTraces({});
    setRightTab("findings");
  }

  async function handleAnalyze(overrideText, labelOverride) {
    const payload = typeof overrideText === "string" ? overrideText : text;
    if (!payload.trim()) {
      setError("Upload a .txt contract, paste plain text, or click a sample contract below.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const data = await analyzeContract({
        text: payload,
        model,
        useHeadings,
        checkProlog,
      });
      initResultView(data, labelOverride || sourceLabel || "Pasted contract");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function processUploadedFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".txt")) {
      setError("Only plain-text .txt files are supported.");
      return;
    }
    if (file.size === 0) {
      setError("Uploaded file is empty.");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setError("Uploaded file exceeds the 250 KB maximum size.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const data = await uploadContractFile({
        file,
        model,
        useHeadings,
        checkProlog,
      });
      initResultView(data, file.name);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleFileChange(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    processUploadedFile(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    processUploadedFile(file);
  }

  function jumpToClause(clauseId) {
    setFilterCat("ALL");
    setActiveClauseId(clauseId);
    setHighlightedClauseId(clauseId);
    // Defer scroll slightly in case filterCat reset re-mounted the clause element
    setTimeout(() => {
      const el = clauseRefs.current[clauseId];
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 30);
    setTimeout(() => {
      setHighlightedClauseId((prev) => (prev === clauseId ? null : prev));
    }, 1800);
  }

  function jumpToRule(ruleId) {
    setRightTab("findings");
    setExpandedRuleId(ruleId);
  }

  // ---------------------------------------------------------------------------
  // START SCREEN: Drag-and-drop .txt + Paste toggle + 1-click Sample Cards
  // ---------------------------------------------------------------------------
  if (!result) {
    return (
      <div className="mx-auto max-w-4xl py-2 space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="space-y-1">
            <h2 className="font-serif text-2xl font-bold tracking-tight text-slate-950">
              Contract Analyzer
            </h2>
            <p className="text-sm text-slate-700">
              Upload a plain-text <code className="font-mono text-xs">.txt</code> contract, paste
              text, or launch a sample agreement to classify clauses, extract terms, and evaluate
              rules R1–R10.
            </p>
          </div>

          {/* Upload / Paste segmented toggle */}
          <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
            <button
              type="button"
              onClick={() => {
                setInputMode("upload");
                setError("");
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                inputMode === "upload"
                  ? "bg-slate-900 text-white"
                  : "text-slate-700 hover:text-slate-950"
              }`}
            >
              <Upload className="h-3.5 w-3.5" />
              Upload .txt
            </button>
            <button
              type="button"
              onClick={() => {
                setInputMode("paste");
                setError("");
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                inputMode === "paste"
                  ? "bg-slate-900 text-white"
                  : "text-slate-700 hover:text-slate-950"
              }`}
            >
              <FileText className="h-3.5 w-3.5" />
              Paste Text
            </button>
          </div>
        </div>

        {/* Main Input Card */}
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
          {inputMode === "upload" ? (
            <div>
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={handleDrop}
                onClick={() => !loading && fileInputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    if (!loading) fileInputRef.current?.click();
                  }
                }}
                className={`cursor-pointer rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
                  dragActive
                    ? "border-slate-900 bg-slate-100/80"
                    : "border-slate-300 bg-slate-50/70 hover:border-slate-500 hover:bg-slate-50"
                } ${loading ? "opacity-60 pointer-events-none" : ""}`}
              >
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-white border border-slate-200 text-slate-800 shadow-2xs">
                  <Upload className="h-5 w-5" />
                </div>
                <p className="mt-3 text-sm font-semibold text-slate-900">
                  {loading ? "Analyzing uploaded contract..." : "Drop a .txt contract here, or click to browse"}
                </p>
                <p className="mt-1 text-xs text-slate-600">
                  UTF-8 plain text only · Max 250 KB (250,000 characters) · Processed strictly in memory
                </p>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,text/plain"
                className="hidden"
                onChange={handleFileChange}
              />
            </div>
          ) : (
            <div className="space-y-3">
              <textarea
                value={text}
                onChange={(e) => {
                  setText(e.target.value);
                  if (sourceLabel && e.target.value !== text) setSourceLabel("");
                }}
                rows={8}
                maxLength={MAX_CHARS}
                placeholder="Paste contract text here (blank lines between clauses give the cleanest segmentation)..."
                className="w-full resize-y rounded-xl border border-slate-300 bg-white p-4 font-serif text-sm leading-6 text-slate-900 placeholder:font-sans placeholder:text-slate-500 focus:border-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15 transition"
              />
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
                <span>Max 250,000 characters · UTF-8 plain text</span>
                <span className="font-mono font-medium text-slate-700">
                  {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()} chars
                </span>
              </div>
              <button
                type="button"
                disabled={loading}
                onClick={() => handleAnalyze()}
                className="w-full flex items-center justify-center gap-2 rounded-xl bg-slate-900 px-5 py-3 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 transition"
              >
                <span>{loading ? "Analyzing Contract..." : "Analyze Pasted Contract"}</span>
                {!loading && <ArrowRight className="h-4 w-4" />}
              </button>
            </div>
          )}

          {/* Analysis Options */}
          <div className="rounded-xl border border-slate-200 bg-slate-50/90 p-4 space-y-3">
            <div className="flex flex-wrap items-center gap-4 text-sm">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                Model
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {[
                  { id: "mlp", label: "MLP (Primary)" },
                  { id: "decision_tree", label: "Decision Tree" },
                  { id: "baseline", label: "Baseline" },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setModel(opt.id)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold border transition ${
                      model === opt.id
                        ? "border-slate-900 bg-slate-900 text-white"
                        : "border-slate-300 bg-white text-slate-800 hover:bg-slate-100"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-6 pt-3 border-t border-slate-200">
              <Toggle checked={useHeadings} onChange={setUseHeadings} label="Use headings" />
              <Toggle
                checked={checkProlog && swiplAvailable}
                disabled={!swiplAvailable}
                onChange={setCheckProlog}
                label="Check with SWI-Prolog"
              />
            </div>
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-xl border border-rose-300 bg-rose-50 px-3.5 py-2.5 text-sm font-medium text-rose-900">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <p className="text-center text-xs text-slate-600">
            Processed strictly in memory (never stored or logged) ·{" "}
            <strong className="text-slate-800">{DISCLAIMER_TEXT}</strong>
          </p>
        </div>

        {/* 1-Click Sample Contracts */}
        {samples.length > 0 && (
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                1-Click Sample Contracts
              </h3>
              <span className="text-xs text-slate-500">Runs with selected model & options above</span>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {samples.map((s) => (
                <div
                  key={s.id}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs flex flex-col justify-between gap-3"
                >
                  <div className="space-y-1">
                    <div className="text-sm font-bold text-slate-900 leading-snug">{s.title}</div>
                    <p className="text-xs text-slate-600 line-clamp-2 font-serif">
                      {s.text.slice(0, 120).trim()}…
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => handleAnalyze(s.text, s.title)}
                      className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 transition"
                    >
                      <span>{loading ? "Running..." : "Analyze"}</span>
                      {!loading && <ArrowRight className="h-3.5 w-3.5" />}
                    </button>
                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => {
                        setText(s.text);
                        setSourceLabel(s.title);
                        setInputMode("paste");
                        setError("");
                      }}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
                      title="Open text in editor"
                    >
                      Edit
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    );
  }

  // ---------------------------------------------------------------------------
  // RESULTS VIEW: Compact Summary Strip + 2-Pane Layout
  // (Left: Document with Highlights | Right: Findings & Extracted Facts)
  // ---------------------------------------------------------------------------
  const visibleClauses = result.clauses.filter((cl) => {
    if (filterCat === "ALL") return true;
    if (filterCat === "TAGGED") return cl.predicted_categories.length > 0;
    return cl.predicted_categories.some((p) => p.category === filterCat);
  });

  const reviewFlags = result.flags.filter(
    (f) => (RULE_META[f.rule_id]?.severity || "info") === "review"
  );
  const infoFlags = result.flags.filter(
    (f) => (RULE_META[f.rule_id]?.severity || "info") !== "review"
  );

  const prologBadge = (() => {
    if (!result.prolog_check) {
      return {
        label: "Prolog: Skipped",
        cls: "border-slate-200 bg-slate-100 text-slate-700",
      };
    }
    if (!result.prolog_check.swipl_available) {
      return {
        label: "Prolog: Unavailable",
        cls: "border-slate-200 bg-slate-100 text-slate-700",
      };
    }
    if (result.prolog_check.agreement_pct === 100) {
      return {
        label: "Prolog: 100% Agreed",
        cls: "border-emerald-200 bg-emerald-50 text-emerald-800",
      };
    }
    return {
      label: `Prolog: ${result.prolog_check.agreement_pct}% Agreed`,
      cls: "border-rose-200 bg-rose-50 text-rose-800",
    };
  })();

  return (
    <div className="space-y-4">
      {/* Compact Summary Strip */}
      <section className="rounded-2xl border border-slate-200 bg-white px-5 py-4 shadow-sm space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-lg font-bold tracking-tight text-slate-950 truncate">
              {sourceLabel}
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Model: <strong className="text-slate-800">{result.model.toUpperCase()}</strong>
              <span className="mx-1.5 text-slate-400">·</span>
              {result.mode === "no_headings" ? "Headings stripped" : "With headings"}
              <span className="mx-1.5 text-slate-400">·</span>
              <strong className="text-slate-800">{DISCLAIMER_TEXT}</strong>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setResult(null)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 transition"
            >
              <Plus className="h-3.5 w-3.5" />
              New Analysis
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile("legal_audit_report.md", buildMarkdownReport(result), "text/markdown")
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 transition"
            >
              <FileText className="h-3.5 w-3.5" />
              Export MD
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile("legal_audit_report.json", buildJsonExport(result), "application/json")
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 transition"
            >
              <Download className="h-3.5 w-3.5" />
              Export JSON
            </button>
          </div>
        </div>

        {/* Metric Pills & Prolog Badge */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2.5 border-t border-slate-100">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-semibold text-slate-800">
              <FileText className="h-3.5 w-3.5 text-slate-500" />
              {result.summary.total_clauses} Clauses ({result.summary.flagged_clauses} matched)
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
                reviewFlags.length > 0
                  ? "border-rose-200 bg-rose-50 text-rose-800"
                  : "border-slate-200 bg-slate-50 text-slate-700"
              }`}
            >
              <ShieldAlert className="h-3.5 w-3.5" />
              {reviewFlags.length > 0
                ? `${reviewFlags.length} Review recommended`
                : "No flag (review)"}
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-xs font-semibold text-sky-900">
              <BookmarkCheck className="h-3.5 w-3.5" />
              {infoFlags.length} Informational
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${prologBadge.cls}`}
            >
              <Scale className="h-3.5 w-3.5" />
              {prologBadge.label}
            </span>
          </div>

          {onOpenGuide && (
            <button
              type="button"
              onClick={onOpenGuide}
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-950"
            >
              <HelpCircle className="h-3.5 w-3.5" />
              Reference Guide
            </button>
          )}
        </div>
      </section>

      {/* 2-Pane Layout: Left Document with Highlights | Right Findings & Extracted Facts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* LEFT PANE: Document with Highlights */}
        <section className="lg:col-span-7 rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden flex flex-col">
          <div className="border-b border-slate-200 bg-slate-50/90 px-4 py-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Contract Document Viewer</h3>
              <p className="text-[11px] text-slate-600">
                Amber highlights mark extracted facts · Colored borders mark rule-supporting clauses
              </p>
            </div>
            <select
              value={filterCat}
              onChange={(e) => setFilterCat(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900 focus:border-slate-900 focus:outline-none"
            >
              <option value="ALL">All clauses ({result.clauses.length})</option>
              <option value="TAGGED">Matched only ({result.summary.flagged_clauses})</option>
              {result.summary.categories_detected.map((cat) => (
                <option key={cat} value={cat}>
                  {cat} ({result.summary.category_counts[cat]})
                </option>
              ))}
            </select>
          </div>

          <div className="max-h-[700px] overflow-y-auto divide-y divide-slate-100">
            {visibleClauses.length === 0 ? (
              <div className="p-8 text-center text-sm text-slate-600">
                No clauses match the current filter.
              </div>
            ) : (
              visibleClauses.map((cl) => {
                const clauseRules = result.flags.filter((f) =>
                  f.supporting_clause_ids.includes(cl.clause_id)
                );
                const hasReviewRule = clauseRules.some(
                  (f) => (RULE_META[f.rule_id]?.severity || "info") === "review"
                );
                const hasInfoRule = clauseRules.length > 0 && !hasReviewRule;
                const isSelected = activeClauseId === cl.clause_id;
                const isPulsing = highlightedClauseId === cl.clause_id;

                return (
                  <article
                    key={cl.clause_id}
                    ref={(el) => {
                      clauseRefs.current[cl.clause_id] = el;
                    }}
                    onClick={() => setActiveClauseId(cl.clause_id)}
                    className={`px-5 py-4 transition border-l-4 ${
                      hasReviewRule
                        ? "border-l-rose-500"
                        : hasInfoRule
                        ? "border-l-sky-500"
                        : "border-l-transparent"
                    } ${isSelected ? "bg-slate-50/80" : "bg-white hover:bg-slate-50/40"} ${
                      isPulsing ? "clause-highlight" : ""
                    }`}
                  >
                    <div className="flex flex-wrap items-start justify-between gap-2 mb-2">
                      <div className="flex flex-wrap items-baseline gap-2">
                        <span className="font-mono text-xs font-bold text-slate-500">
                          {cl.clause_number.startsWith("#")
                            ? `§${cl.clause_index + 1}`
                            : `Clause ${cl.clause_number}`}
                        </span>
                        {cl.heading && (
                          <h4 className="text-sm font-bold text-slate-900">{cl.heading}</h4>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        {clauseRules.map((f) => {
                          const isRev = (RULE_META[f.rule_id]?.severity || "info") === "review";
                          return (
                            <button
                              key={f.rule_id}
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                jumpToRule(f.rule_id);
                              }}
                              className={`rounded-md px-2 py-0.5 text-[11px] font-semibold border transition ${
                                isRev
                                  ? "border-rose-200 bg-rose-50 text-rose-800 hover:bg-rose-100"
                                  : "border-sky-200 bg-sky-50 text-sky-900 hover:bg-sky-100"
                              }`}
                              title={RULE_META[f.rule_id]?.title || f.flag_name}
                            >
                              {f.rule_id}: {RULE_META[f.rule_id]?.title || f.flag_name}
                            </button>
                          );
                        })}

                        {onSendToPlayground && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onSendToPlayground(cl.text);
                            }}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-900 hover:text-white hover:border-slate-900 transition"
                            title="Open this clause in the What-If Comparator"
                          >
                            <FlaskConical className="h-3 w-3" />
                            What-If
                          </button>
                        )}
                      </div>
                    </div>

                    <p className="font-serif text-[15px] leading-7 text-slate-900 whitespace-pre-wrap">
                      {renderHighlightedClauseText(cl.text, result.facts)}
                    </p>

                    {cl.predicted_categories.length > 0 && (
                      <div className="mt-3 flex flex-wrap items-center gap-1.5">
                        {cl.predicted_categories.map((p) => (
                          <span
                            key={p.category}
                            title={CATEGORY_DESCRIPTIONS[p.category] || p.category}
                            className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-800"
                          >
                            <span>{p.category}</span>
                            {result.model !== "baseline" && (
                              <span className="font-mono font-bold text-slate-600">
                                {(p.probability * 100).toFixed(0)}%
                              </span>
                            )}
                          </span>
                        ))}
                      </div>
                    )}
                  </article>
                );
              })
            )}
          </div>
        </section>

        {/* RIGHT PANE: Extracted Facts + Findings / Technical Trace */}
        <aside className="lg:col-span-5 space-y-4">
          {/* Extracted Key Terms */}
          <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
              Extracted Facts
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {[
                {
                  label: "Termination Notice",
                  icon: Clock,
                  value: result.facts.termination_notice_days.length
                    ? result.facts.termination_notice_days.map((d) => `${d} days`).join(", ")
                    : null,
                },
                {
                  label: "Renewal Notice",
                  icon: CalendarClock,
                  value: result.facts.renewal_notice_days.length
                    ? result.facts.renewal_notice_days.map((d) => `${d} days`).join(", ")
                    : null,
                },
                {
                  label: "Governing Law",
                  icon: Landmark,
                  value: result.facts.governing_laws.length
                    ? result.facts.governing_laws.join(", ")
                    : null,
                },
                {
                  label: "Liability Cap",
                  icon: Shield,
                  value: result.facts.liability_caps.length
                    ? result.facts.liability_caps.join("; ")
                    : null,
                },
              ].map((fact) => {
                const Icon = fact.icon;
                return (
                  <div
                    key={fact.label}
                    className={`rounded-xl border px-3 py-2.5 flex items-start gap-2.5 ${
                      fact.value
                        ? "border-slate-200 bg-white"
                        : "border-dashed border-slate-300 bg-slate-50/70"
                    }`}
                  >
                    <Icon
                      className={`h-4 w-4 mt-0.5 shrink-0 ${
                        fact.value ? "text-amber-700" : "text-slate-400"
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-[11px] font-medium text-slate-600">{fact.label}</div>
                      <div
                        className={`text-xs break-words ${
                          fact.value ? "font-bold text-slate-950" : "italic text-slate-500"
                        }`}
                      >
                        {fact.value || "Not specified"}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Findings / Technical Trace Panel */}
          <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
            <div className="border-b border-slate-200 bg-slate-50/90 px-4 py-2.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setRightTab("findings")}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    rightTab === "findings"
                      ? "bg-slate-900 text-white"
                      : "text-slate-700 hover:bg-white"
                  }`}
                >
                  Rule Findings ({result.flags.length})
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab("trace")}
                  className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    rightTab === "trace"
                      ? "bg-slate-900 text-white"
                      : "text-slate-700 hover:bg-white"
                  }`}
                >
                  Rule Trace
                </button>
              </div>
              <span className="text-[11px] text-slate-500">R1–R10</span>
            </div>

            {rightTab === "findings" ? (
              result.flags.length === 0 ? (
                <div className="p-6 text-center space-y-1">
                  <span className="inline-block rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700">
                    No flag
                  </span>
                  <p className="text-xs text-slate-600 pt-1">
                    No symbolic rules fired for this contract.
                  </p>
                </div>
              ) : (
                <div className="max-h-[520px] overflow-y-auto divide-y divide-slate-200">
                  {result.flags.map((flag) => {
                    const meta = RULE_META[flag.rule_id] || {
                      title: flag.flag_name.replace(/_/g, " "),
                      severity: "info",
                      plainWhy: flag.message,
                    };
                    const isReview = meta.severity === "review";
                    const isOpen = expandedRuleId === flag.rule_id;

                    return (
                      <div
                        key={flag.rule_id}
                        className={`border-l-4 ${
                          isReview ? "border-l-rose-500" : "border-l-sky-500"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => setExpandedRuleId(isOpen ? null : flag.rule_id)}
                          className={`w-full px-4 py-3 flex items-start justify-between gap-2 text-left transition ${
                            isOpen ? "bg-slate-50" : "hover:bg-slate-50/70"
                          }`}
                        >
                          <div className="flex items-start gap-2 min-w-0">
                            <span className="mt-0.5 text-slate-500 shrink-0">
                              {isOpen ? (
                                <ChevronDown className="h-4 w-4" />
                              ) : (
                                <ChevronRight className="h-4 w-4" />
                              )}
                            </span>
                            <div className="min-w-0">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="font-mono text-xs font-bold text-slate-500">
                                  {flag.rule_id}
                                </span>
                                <span className="text-xs font-bold text-slate-950">
                                  {meta.title}
                                </span>
                              </div>
                              {!isOpen && (
                                <p className="mt-0.5 text-xs text-slate-600 line-clamp-1">
                                  {meta.plainWhy}
                                </p>
                              )}
                            </div>
                          </div>

                          <span
                            className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                              isReview
                                ? "bg-rose-100 text-rose-800"
                                : "bg-sky-100 text-sky-900"
                            }`}
                          >
                            {isReview ? "Review recommended" : "Informational"}
                          </span>
                        </button>

                        {isOpen && (
                          <div className="px-4 pb-3.5 pt-1 pl-10 bg-slate-50/70 border-t border-slate-100 space-y-2.5">
                            <p className="text-xs text-slate-800 leading-relaxed">{meta.plainWhy}</p>

                            <div className="flex flex-wrap items-center gap-1.5 text-xs">
                              <span className="font-semibold text-slate-700">Evidence:</span>
                              {flag.supporting_clause_ids.length > 0 ? (
                                flag.supporting_clause_ids.map((cid, idx) => (
                                  <button
                                    key={cid}
                                    type="button"
                                    onClick={() => jumpToClause(cid)}
                                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-0.5 text-[11px] font-semibold text-slate-900 hover:bg-slate-900 hover:text-white transition"
                                  >
                                    Clause {flag.clause_numbers[idx] || idx + 1} →
                                  </button>
                                ))
                              ) : (
                                <span className="italic text-slate-600">
                                  Absence rule — no matching clause found
                                </span>
                              )}
                            </div>

                            <div>
                              <button
                                type="button"
                                onClick={() =>
                                  setOpenRuleTraces((prev) => ({
                                    ...prev,
                                    [flag.rule_id]: !prev[flag.rule_id],
                                  }))
                                }
                                className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-950"
                              >
                                {openRuleTraces[flag.rule_id] ? (
                                  <ChevronDown className="h-3 w-3" />
                                ) : (
                                  <ChevronRight className="h-3 w-3" />
                                )}
                                {openRuleTraces[flag.rule_id] ? "Hide trace" : "Show trace"}
                              </button>
                              {openRuleTraces[flag.rule_id] && (
                                <div className="mt-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-[11px] font-mono text-slate-700 space-y-1">
                                  <div>
                                    <strong>rule:</strong> {flag.rule_id} ({flag.flag_name}) ·{" "}
                                    <strong>pass:</strong> {flag.iteration}
                                  </div>
                                  <div>
                                    <strong>facts_used:</strong> [{flag.facts_used.join(", ")}]
                                  </div>
                                </div>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )
            ) : (
              <div className="p-4 overflow-x-auto max-h-[520px] overflow-y-auto">
                {result.flags.length === 0 ? (
                  <p className="text-xs text-slate-600">No flag — no rules fired.</p>
                ) : (
                  <table className="w-full text-left text-[11px] border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-600">
                        <th className="py-1.5 pr-2 font-semibold">Rule</th>
                        <th className="py-1.5 pr-2 font-semibold">Pass</th>
                        <th className="py-1.5 pr-2 font-semibold">Clauses</th>
                        <th className="py-1.5 font-semibold">Facts Used</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {result.flags.map((f) => (
                        <tr key={f.rule_id}>
                          <td className="py-2 pr-2 font-bold text-slate-950">{f.rule_id}</td>
                          <td className="py-2 pr-2 text-slate-700">{f.iteration}</td>
                          <td className="py-2 pr-2 text-slate-700">
                            {f.clause_numbers.length ? f.clause_numbers.join(", ") : "N/A"}
                          </td>
                          <td className="py-2 text-slate-700">{f.facts_used.join(" AND ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
          </section>
        </aside>
      </div>
    </div>
  );
}
