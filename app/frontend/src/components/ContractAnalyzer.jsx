import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileText,
  Filter,
  GitBranch,
  Scale,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";
import { analyzeContract, uploadContractFile } from "../api";
import { CATEGORY_STYLES } from "../constants";

const MAX_CHARS = 250_000;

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
    `> **Disclaimer:** ${res.disclaimer}`,
    `> ${res.segmentation_note}`,
    "",
    `- **Model:** ${res.model} (${res.mode})`,
    `- **Clauses Analyzed:** ${res.summary.total_clauses}`,
    `- **Key Clauses Detected:** ${res.summary.flagged_clauses}`,
    `- **Audit Flags Triggered:** ${res.summary.total_flags}`,
    "",
    "## Extracted Structured Facts",
    `- Termination Notice Days: ${res.facts.termination_notice_days.join(", ") || "None"}`,
    `- Renewal Notice Days: ${res.facts.renewal_notice_days.join(", ") || "None"}`,
    `- Liability Caps: ${res.facts.liability_caps.join("; ") || "None"}`,
    `- Governing Law: ${res.facts.governing_laws.join(", ") || "None"}`,
    "",
    "## Triggered Rules & Traceable Explanations",
  ];
  if (res.flags.length === 0) {
    lines.push("No rules fired for this contract.");
  } else {
    for (const f of res.flags) {
      lines.push(
        `\n### [${f.rule_id}] ${f.flag_name} (Forward-chain Pass ${f.iteration})`,
        `- **Description:** ${f.message}`,
        `- **Clauses:** ${f.clause_numbers.length ? f.clause_numbers.join(", ") : "N/A (absence rule)"}`,
        `- **Facts Used:** ${f.facts_used.join("; ")}`,
        `- **Supporting Text:** ${f.supporting_texts[0] || ""}`,
        `- **Notice:** ${f.disclaimer}`
      );
    }
  }
  return lines.join("\n") + "\n";
}

export default function ContractAnalyzer({ samples, swiplAvailable }) {
  const [text, setText] = useState("");
  const [model, setModel] = useState("mlp");
  const [useHeadings, setUseHeadings] = useState(false);
  const [checkProlog, setCheckProlog] = useState(Boolean(swiplAvailable));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [filterCat, setFilterCat] = useState("ALL");
  const [highlightedIds, setHighlightedIds] = useState([]);
  const fileInputRef = useRef(null);

  async function handleAnalyze(overrideText) {
    const payloadText = typeof overrideText === "string" ? overrideText : text;
    if (!payloadText.trim()) {
      setError("Paste a contract or load a sample before analyzing.");
      return;
    }
    setError("");
    setLoading(true);
    setFilterCat("ALL");
    setHighlightedIds([]);
    try {
      const data = await analyzeContract({
        text: payloadText,
        model,
        useHeadings,
        checkProlog,
      });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleFileChange(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setError("");
    setLoading(true);
    setFilterCat("ALL");
    setHighlightedIds([]);
    try {
      const data = await uploadContractFile({
        file,
        model,
        useHeadings,
        checkProlog,
      });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function jumpToClauses(clauseIds) {
    if (!clauseIds || clauseIds.length === 0) return;
    setFilterCat("ALL");
    setHighlightedIds(clauseIds);
    setTimeout(() => {
      const el = document.getElementById(`clause-${clauseIds[0]}`);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }, 50);
  }

  const visibleClauses = result
    ? result.clauses.filter((cl) => {
        if (filterCat === "ALL") return true;
        if (filterCat === "FLAGGED") return cl.predicted_categories.length > 0;
        return cl.predicted_categories.some((p) => p.category === filterCat);
      })
    : [];

  return (
    <div className="space-y-6">
      {/* Input & Controls Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Contract Input</h2>
            <p className="text-xs text-slate-500">
              Processed strictly in memory — uploaded or pasted text is never stored or logged.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => {
                  setText(s.text);
                  handleAnalyze(s.text);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 hover:border-slate-300 transition"
                title={s.description}
              >
                <Sparkles className="h-3.5 w-3.5 text-amber-600" />
                {s.id === "sample_commercial_saas" ? "Sample: SaaS (Chained R10)" : "Sample: Absence Rules"}
              </button>
            ))}
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 hover:border-slate-300 transition"
            >
              <Upload className="h-3.5 w-3.5 text-slate-500" />
              Upload .txt
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,text/plain"
              className="hidden"
              onChange={handleFileChange}
            />
          </div>
        </div>

        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={6}
          maxLength={MAX_CHARS}
          placeholder="Paste a plain-text commercial contract here (blank lines between clauses work best)..."
          className="w-full rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 font-serif text-sm text-slate-800 placeholder:font-sans placeholder:text-slate-400 focus:border-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/10 transition"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
            <label className="flex items-center gap-2">
              <span className="font-medium text-slate-700">Classifier:</span>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-slate-900 focus:outline-none"
              >
                <option value="mlp">MLP (10k TF-IDF, Primary)</option>
                <option value="decision_tree">Decision Tree (Interpretable)</option>
                <option value="baseline">Keyword / Regex Baseline</option>
              </select>
            </label>

            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useHeadings}
                onChange={(e) => setUseHeadings(e.target.checked)}
                className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
              />
              <span>Include headings</span>
            </label>

            <label
              className={`inline-flex items-center gap-1.5 select-none ${
                swiplAvailable ? "cursor-pointer" : "opacity-50 cursor-not-allowed"
              }`}
              title={
                swiplAvailable
                  ? "Cross-check Python forward chaining against SWI-Prolog (rules.pl)"
                  : "SWI-Prolog (swipl) not installed on server"
              }
            >
              <input
                type="checkbox"
                checked={checkProlog && swiplAvailable}
                disabled={!swiplAvailable}
                onChange={(e) => setCheckProlog(e.target.checked)}
                className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
              />
              <span>Cross-check with SWI-Prolog</span>
            </label>

            <span className="font-mono text-[11px] text-slate-400">
              {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()} chars
            </span>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() => handleAnalyze()}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-slate-800 disabled:opacity-50 transition"
          >
            <Scale className="h-4 w-4" />
            {loading ? "Analyzing..." : "Analyze Contract"}
          </button>
        </div>

        {error && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Results Workspace */}
      {result && (
        <div className="space-y-5">
          {/* KPI + Extracted Facts Bar */}
          <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-6">
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                    Clauses
                  </div>
                  <div className="text-xl font-bold text-slate-900">
                    {result.summary.total_clauses}
                  </div>
                </div>
                <div className="h-8 w-px bg-slate-200" />
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                    Key Clauses
                  </div>
                  <div className="text-xl font-bold text-slate-900">
                    {result.summary.flagged_clauses}
                  </div>
                </div>
                <div className="h-8 w-px bg-slate-200" />
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                    Flags Fired
                  </div>
                  <div className="text-xl font-bold text-amber-600">
                    {result.summary.total_flags}
                  </div>
                </div>
                {result.prolog_check && (
                  <>
                    <div className="h-8 w-px bg-slate-200" />
                    <div>
                      <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                        SWI-Prolog Check
                      </div>
                      {result.prolog_check.swipl_available ? (
                        <div className="inline-flex items-center gap-1.5 text-sm font-semibold text-emerald-700">
                          <CheckCircle2 className="h-4 w-4" />
                          {result.prolog_check.agreement_pct}% Agreed
                        </div>
                      ) : (
                        <div className="text-xs font-medium text-slate-500">swipl unavailable</div>
                      )}
                    </div>
                  </>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      "legal_audit_report.json",
                      JSON.stringify(result, null, 2),
                      "application/json"
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export JSON
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile("legal_audit_report.md", buildMarkdownReport(result), "text/markdown")
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
                >
                  <FileText className="h-3.5 w-3.5" />
                  Export Markdown
                </button>
              </div>
            </div>

            {/* Extracted Facts Strip */}
            <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-slate-500 mr-1">Extracted Facts:</span>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                Termination Notice:{" "}
                <strong>
                  {result.facts.termination_notice_days.length
                    ? `${result.facts.termination_notice_days.join(", ")} days`
                    : "None"}
                </strong>
              </span>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                Renewal Notice:{" "}
                <strong>
                  {result.facts.renewal_notice_days.length
                    ? `${result.facts.renewal_notice_days.join(", ")} days`
                    : "None"}
                </strong>
              </span>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                Governing Law:{" "}
                <strong>{result.facts.governing_laws.join(", ") || "None"}</strong>
              </span>
              <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                Liability Cap:{" "}
                <strong>{result.facts.liability_caps.join("; ") || "None"}</strong>
              </span>
            </div>
          </section>

          {/* Split-Pane Reader + Explanations */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Left Pane: Annotated Contract Reader */}
            <section className="lg:col-span-7 rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
              <div className="border-b border-slate-200 bg-slate-50/80 px-4 py-3">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Annotated Contract Reader
                  </h3>
                  <span className="text-xs text-slate-500">
                    Showing {visibleClauses.length} of {result.clauses.length} clauses
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Filter className="h-3.5 w-3.5 text-slate-400 mr-1" />
                  <button
                    type="button"
                    onClick={() => setFilterCat("ALL")}
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border transition ${
                      filterCat === "ALL"
                        ? "bg-slate-900 text-white border-slate-900"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-100"
                    }`}
                  >
                    All
                  </button>
                  <button
                    type="button"
                    onClick={() => setFilterCat("FLAGGED")}
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border transition ${
                      filterCat === "FLAGGED"
                        ? "bg-slate-900 text-white border-slate-900"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-100"
                    }`}
                  >
                    Key Clauses Only ({result.summary.flagged_clauses})
                  </button>
                  {result.summary.categories_detected.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setFilterCat(cat)}
                      className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium border transition ${
                        filterCat === cat
                          ? "bg-slate-900 text-white border-slate-900"
                          : CATEGORY_STYLES[cat] || "bg-slate-100 text-slate-700 border-slate-200"
                      }`}
                    >
                      {cat} ({result.summary.category_counts[cat]})
                    </button>
                  ))}
                </div>
              </div>

              <div className="divide-y divide-slate-100 max-h-[680px] overflow-y-auto">
                {visibleClauses.map((cl) => {
                  const isHighlighted = highlightedIds.includes(cl.clause_id);
                  return (
                    <article
                      key={cl.clause_id}
                      id={`clause-${cl.clause_id}`}
                      className={`p-4 transition ${
                        isHighlighted
                          ? "bg-amber-50/70 ring-2 ring-inset ring-amber-400 clause-highlight"
                          : cl.predicted_categories.length > 0
                          ? "bg-white"
                          : "bg-slate-50/30"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[11px] font-semibold rounded bg-slate-100 px-1.5 py-0.5 text-slate-600">
                            Clause {cl.clause_number}
                          </span>
                          {cl.heading && (
                            <span className="text-xs font-semibold text-slate-700">
                              {cl.heading}
                            </span>
                          )}
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {cl.predicted_categories.map((p) => (
                            <span
                              key={p.category}
                              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                                CATEGORY_STYLES[p.category] || "bg-slate-100 text-slate-700"
                              }`}
                            >
                              {p.category}
                              {result.model !== "baseline" && (
                                <span className="font-mono opacity-75">
                                  {Math.round(p.probability * 100)}%
                                </span>
                              )}
                            </span>
                          ))}
                        </div>
                      </div>
                      <p className="font-serif text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
                        {cl.text}
                      </p>
                    </article>
                  );
                })}
              </div>
            </section>

            {/* Right Pane: Forward-Chaining Rules & Traceable Explanations */}
            <section className="lg:col-span-5 rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
              <div className="border-b border-slate-200 bg-slate-50/80 px-4 py-3 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">
                  Fired Rules & Traceable Explanations
                </h3>
                <span className="text-xs font-mono text-slate-500">R1–R10</span>
              </div>

              <div className="p-4 space-y-3 max-h-[680px] overflow-y-auto">
                {result.flags.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-xs text-slate-500">
                    No informational rules fired for this contract.
                  </div>
                ) : (
                  result.flags.map((flag) => (
                    <div
                      key={flag.rule_id}
                      className="rounded-xl border border-slate-200 bg-slate-50/50 p-3.5 space-y-2.5 hover:border-slate-300 transition"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="inline-flex items-center justify-center rounded-md bg-slate-900 px-2 py-0.5 font-mono text-xs font-bold text-white">
                            {flag.rule_id}
                          </span>
                          <span className="text-sm font-semibold text-slate-900">
                            {flag.flag_name}
                          </span>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            flag.iteration > 1
                              ? "bg-purple-100 text-purple-800"
                              : "bg-slate-200/70 text-slate-700"
                          }`}
                        >
                          {flag.iteration > 1 && <GitBranch className="h-3 w-3" />}
                          Pass {flag.iteration}
                          {flag.iteration > 1 ? " · Chained" : ""}
                        </span>
                      </div>

                      <p className="text-xs text-slate-600">{flag.message}</p>

                      {/* Facts Used */}
                      <div className="flex flex-wrap gap-1">
                        {flag.facts_used.map((fact, idx) => (
                          <span
                            key={idx}
                            className="rounded bg-white border border-slate-200 px-1.5 py-0.5 font-mono text-[10px] text-slate-700"
                          >
                            {fact}
                          </span>
                        ))}
                      </div>

                      {/* Supporting Clause Jump Buttons */}
                      <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-200/70">
                        {flag.supporting_clause_ids.length > 0 ? (
                          <button
                            type="button"
                            onClick={() => jumpToClauses(flag.supporting_clause_ids)}
                            className="inline-flex items-center gap-1 text-xs font-semibold text-amber-700 hover:text-amber-900 underline decoration-amber-400 underline-offset-2"
                          >
                            Highlight Clause{" "}
                            {flag.clause_numbers.length
                              ? flag.clause_numbers.join(", ")
                              : "Evidence"}
                          </button>
                        ) : (
                          <span className="text-[11px] italic text-slate-500">
                            Absence rule (no matching clause found)
                          </span>
                        )}
                        <span className="inline-flex items-center gap-1 text-[10px] text-slate-400">
                          <ShieldAlert className="h-3 w-3" />
                          {flag.disclaimer}
                        </span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
