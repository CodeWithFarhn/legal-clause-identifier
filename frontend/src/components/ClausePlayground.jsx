import React, { useState } from "react";
import { AlertTriangle, ChevronRight, GitFork, Sparkles } from "lucide-react";
import { analyzeClause } from "../api";
import { CATEGORY_STYLES, EXAMPLE_CLAUSES } from "../constants";

const MAX_CLAUSE_CHARS = 10_000;

export default function ClausePlayground() {
  const [text, setText] = useState(EXAMPLE_CLAUSES[0].text);
  const [useHeadings, setUseHeadings] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedCat, setSelectedCat] = useState(null);

  async function handleClassify(overrideText) {
    const payload = typeof overrideText === "string" ? overrideText : text;
    if (!payload.trim()) {
      setError("Enter a clause to classify.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const data = await analyzeClause({ text: payload, useHeadings });
      setResult(data);
      const top = data.predictions[0]?.category || null;
      setSelectedCat(top);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const activePrediction =
    result?.predictions.find((p) => p.category === selectedCat) || result?.predictions[0];

  return (
    <div className="space-y-6">
      {/* Clause Input Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Single-Clause Playground</h2>
            <p className="text-xs text-slate-500">
              Inspect all 10 MLP probabilities against tuned thresholds, compare MLP vs. Decision Tree vs. Baseline, and trace the Decision Tree path.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_CLAUSES.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => {
                  setText(ex.text);
                  handleClassify(ex.text);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 transition"
              >
                <Sparkles className="h-3 w-3 text-amber-600" />
                {ex.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={4}
          maxLength={MAX_CLAUSE_CHARS}
          placeholder="Paste a single contract clause..."
          className="w-full rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 font-serif text-sm text-slate-800 placeholder:font-sans placeholder:text-slate-400 focus:border-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/10 transition"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-4 text-xs text-slate-600">
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={useHeadings}
                onChange={(e) => setUseHeadings(e.target.checked)}
                className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
              />
              <span>Include heading text</span>
            </label>
            <span className="font-mono text-[11px] text-slate-400">
              {text.length.toLocaleString()} / {MAX_CLAUSE_CHARS.toLocaleString()} chars
            </span>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() => handleClassify()}
            className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-slate-800 disabled:opacity-50 transition"
          >
            {loading ? "Classifying..." : "Classify Clause"}
          </button>
        </div>

        {error && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {result && (
        <div className="space-y-5">
          {/* Side-by-side Model Summary */}
          <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              {
                title: "MLP (10k TF-IDF, Primary)",
                items: result.mlp_predicted_categories,
                accent: "border-slate-900",
              },
              {
                title: "Decision Tree (Interpretable)",
                items: result.dt_predicted_categories,
                accent: "border-amber-500",
              },
              {
                title: "Keyword / Regex Baseline",
                items: result.baseline_predicted_categories,
                accent: "border-slate-300",
              },
            ].map((card) => (
              <div
                key={card.title}
                className={`rounded-2xl border border-slate-200 border-t-4 ${card.accent} bg-white p-4 shadow-sm`}
              >
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  {card.title}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {card.items.length > 0 ? (
                    card.items.map((cat) => (
                      <span
                        key={cat}
                        className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                          CATEGORY_STYLES[cat] || "bg-slate-100 text-slate-800"
                        }`}
                      >
                        {cat}
                      </span>
                    ))
                  ) : (
                    <span className="text-xs italic text-slate-400">None (no key clause)</span>
                  )}
                </div>
              </div>
            ))}
          </section>

          {/* 10-Category Probabilities + Decision Tree Path Inspector */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* Probability Bars with Threshold Markers */}
            <section className="lg:col-span-7 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    All 10 Category Probabilities & Tuned Thresholds
                  </h3>
                  <p className="text-xs text-slate-500">
                    Vertical dark line marks each category&apos;s validation-tuned MLP threshold. Click any row to inspect its Decision Tree path.
                  </p>
                </div>
              </div>

              <div className="space-y-2.5">
                {result.predictions.map((row) => {
                  const pct = Math.min(100, Math.max(0, row.mlp_prob * 100));
                  const thrPct = Math.min(100, Math.max(0, row.mlp_threshold * 100));
                  const isSelected = activePrediction?.category === row.category;
                  return (
                    <button
                      key={row.category}
                      type="button"
                      onClick={() => setSelectedCat(row.category)}
                      className={`w-full text-left rounded-xl border p-3 transition ${
                        isSelected
                          ? "border-slate-900 bg-slate-50 ring-1 ring-slate-900"
                          : "border-slate-100 bg-white hover:border-slate-300"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                        <span className="text-xs font-semibold text-slate-900">
                          {row.category}
                        </span>
                        <div className="flex items-center gap-1.5 text-[11px] font-mono">
                          <span
                            className={`rounded px-1.5 py-0.5 font-semibold ${
                              row.mlp_pred
                                ? "bg-emerald-100 text-emerald-800"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            MLP {(row.mlp_prob * 100).toFixed(1)}%
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 ${
                              row.dt_pred
                                ? "bg-amber-100 text-amber-800 font-semibold"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            DT {row.dt_pred ? "YES" : "no"}
                          </span>
                          <span
                            className={`rounded px-1.5 py-0.5 ${
                              row.baseline_pred
                                ? "bg-sky-100 text-sky-800 font-semibold"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            Regex {row.baseline_pred ? "YES" : "no"}
                          </span>
                        </div>
                      </div>

                      {/* Probability Bar with Threshold Tick */}
                      <div className="relative h-2.5 w-full rounded-full bg-slate-100 overflow-visible">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            row.mlp_pred ? "bg-emerald-500" : "bg-slate-400"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                        <div
                          className="absolute -top-1 h-4.5 w-0.5 bg-slate-900"
                          style={{ left: `${thrPct}%`, height: "18px" }}
                          title={`MLP threshold: ${(row.mlp_threshold * 100).toFixed(0)}%`}
                        />
                      </div>
                      <div className="mt-1 flex justify-between text-[10px] font-mono text-slate-400">
                        <span>0%</span>
                        <span>Threshold: {(row.mlp_threshold * 100).toFixed(0)}%</span>
                        <span>100%</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* Decision Tree Path Inspector */}
            <section className="lg:col-span-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex items-center gap-2 mb-1">
                <GitFork className="h-4 w-4 text-amber-600" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Decision Tree Path Inspector
                </h3>
              </div>
              {activePrediction && (
                <div className="space-y-4">
                  <p className="text-xs text-slate-500">
                    Exact root-to-leaf path taken by the interpretable binary tree for{" "}
                    <strong className="text-slate-800">{activePrediction.category}</strong>:
                  </p>

                  <div className="space-y-2">
                    {activePrediction.dt_path.steps.map((step, i) => (
                      <div
                        key={i}
                        className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs"
                      >
                        <span className="font-mono text-[10px] font-bold text-slate-400">
                          {i + 1}
                        </span>
                        <ChevronRight className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                        <span
                          className={`font-mono font-semibold ${
                            step.present ? "text-emerald-700" : "text-slate-600"
                          }`}
                        >
                          {step.condition}
                        </span>
                        <span className="ml-auto font-mono text-[10px] text-slate-400">
                          n={step.node_samples}
                        </span>
                      </div>
                    ))}
                  </div>

                  <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 space-y-1">
                    <div className="text-xs font-semibold text-amber-900">
                      Leaf Outcome:{" "}
                      {activePrediction.dt_pred ? "POSITIVE (above threshold)" : "NEGATIVE"}
                    </div>
                    <div className="font-mono text-[11px] text-amber-800">
                      Leaf p = {(activePrediction.dt_path.leaf_prob * 100).toFixed(1)}% | Threshold ={" "}
                      {(activePrediction.dt_threshold * 100).toFixed(0)}% | Leaf samples ={" "}
                      {activePrediction.dt_path.leaf_samples}
                    </div>
                  </div>

                  <div className="rounded-xl bg-slate-900 p-3 font-mono text-[11px] text-slate-200 leading-relaxed break-words">
                    {activePrediction.dt_path.rule_text}
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
