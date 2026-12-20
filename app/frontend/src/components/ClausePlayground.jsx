import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronRight,
  GitFork,
  MinusCircle,
  RotateCcw,
  Scale,
} from "lucide-react";
import { analyzeClause, analyzeContract } from "../api";
import { CATEGORY_DESCRIPTIONS, EXAMPLE_CLAUSES, RULE_META } from "../constants";

const MAX_CLAUSE_CHARS = 10_000;
const DISCLAIMER_TEXT = "Informational flags only — not legal advice.";

const DEFAULT_ORIGINAL = EXAMPLE_CLAUSES[1].text; // Termination (15 Days)
const DEFAULT_EDITED =
  "Either party may terminate this Agreement for convenience without cause upon thirty (30) days prior written notice to the other party.";

// Lightweight deterministic word-level LCS diff (no external dependency)
function computeWordDiff(originalStr, editedStr) {
  const a = originalStr.trim() ? originalStr.trim().split(/\s+/) : [];
  const b = editedStr.trim() ? editedStr.trim().split(/\s+/) : [];
  const m = a.length;
  const n = b.length;

  // Guard against very long inputs for instant UI responsiveness
  if (m * n > 120_000) {
    return [
      ...a.map((word) => ({ type: "del", word })),
      ...b.map((word) => ({ type: "add", word })),
    ];
  }

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const out = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      out.push({ type: "same", word: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      out.push({ type: "del", word: a[i] });
      i++;
    } else {
      out.push({ type: "add", word: b[j] });
      j++;
    }
  }
  while (i < m) {
    out.push({ type: "del", word: a[i++] });
  }
  while (j < n) {
    out.push({ type: "add", word: b[j++] });
  }
  return out;
}

function formatFactsSummary(facts) {
  if (!facts) return [];
  return [
    {
      label: "Termination Notice",
      value: facts.termination_notice_days?.length
        ? facts.termination_notice_days.map((d) => `${d} days`).join(", ")
        : "None",
      found: Boolean(facts.termination_notice_days?.length),
    },
    {
      label: "Renewal Notice",
      value: facts.renewal_notice_days?.length
        ? facts.renewal_notice_days.map((d) => `${d} days`).join(", ")
        : "None",
      found: Boolean(facts.renewal_notice_days?.length),
    },
    {
      label: "Governing Law",
      value: facts.governing_laws?.length ? facts.governing_laws.join(", ") : "None",
      found: Boolean(facts.governing_laws?.length),
    },
    {
      label: "Liability Cap",
      value: facts.liability_caps?.length ? facts.liability_caps.join("; ") : "None",
      found: Boolean(facts.liability_caps?.length),
    },
  ];
}

function VerdictBadges({ items }) {
  if (!items || items.length === 0) {
    return (
      <span className="inline-flex items-center gap-1 text-xs text-slate-500">
        <MinusCircle className="h-3.5 w-3.5 text-slate-400" />
        No key clause
      </span>
    );
  }
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map((cat) => (
        <span
          key={cat}
          className="inline-flex items-center gap-1 rounded-md bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-xs font-semibold text-emerald-900"
        >
          <CheckCircle2 className="h-3 w-3 text-emerald-600" />
          {cat}
        </span>
      ))}
    </div>
  );
}

export default function ClausePlayground({ seedClause }) {
  const [originalText, setOriginalText] = useState(DEFAULT_ORIGINAL);
  const [editedText, setEditedText] = useState(DEFAULT_EDITED);
  const [useHeadings, setUseHeadings] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Separate classifier output vs rule-engine output for Before (original) and After (edited)
  const [beforeClauseRes, setBeforeClauseRes] = useState(null);
  const [afterClauseRes, setAfterClauseRes] = useState(null);
  const [beforeRuleRes, setBeforeRuleRes] = useState(null);
  const [afterRuleRes, setAfterRuleRes] = useState(null);
  const [selectedCat, setSelectedCat] = useState(null);
  const [dtSide, setDtSide] = useState("after"); // "before" | "after"

  const wordDiff = useMemo(
    () => computeWordDiff(originalText, editedText),
    [originalText, editedText]
  );

  const hasChanges = useMemo(
    () => wordDiff.some((t) => t.type !== "same"),
    [wordDiff]
  );

  async function runComparison(origOverride, editOverride, headingsOverride) {
    const orig = typeof origOverride === "string" ? origOverride : originalText;
    const edit = typeof editOverride === "string" ? editOverride : editedText;
    const headings = typeof headingsOverride === "boolean" ? headingsOverride : useHeadings;

    if (!orig.trim() || !edit.trim()) {
      setError("Enter text in both Original and Edited clause boxes to compare.");
      return;
    }

    setError("");
    setLoading(true);
    try {
      const [origCl, editCl, origRule, editRule] = await Promise.all([
        analyzeClause({ text: orig, useHeadings: headings }),
        analyzeClause({ text: edit, useHeadings: headings }),
        analyzeContract({
          text: orig,
          model: "mlp",
          useHeadings: headings,
          checkProlog: false,
        }),
        analyzeContract({
          text: edit,
          model: "mlp",
          useHeadings: headings,
          checkProlog: false,
        }),
      ]);
      setBeforeClauseRes(origCl);
      setAfterClauseRes(editCl);
      setBeforeRuleRes(origRule);
      setAfterRuleRes(editRule);
      setSelectedCat(editCl.predictions[0]?.category || origCl.predictions[0]?.category || null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  // Auto-populate when coming from "What-If" button on a contract clause
  useEffect(() => {
    if (seedClause?.text) {
      setOriginalText(seedClause.text);
      setEditedText(seedClause.text);
      runComparison(seedClause.text, seedClause.text, useHeadings);
    }
  }, [seedClause]);

  const beforeMap = useMemo(() => {
    const map = {};
    for (const p of beforeClauseRes?.predictions || []) {
      map[p.category] = p;
    }
    return map;
  }, [beforeClauseRes]);

  const activeDtSource = dtSide === "before" ? beforeClauseRes : afterClauseRes;
  const activeDtPrediction =
    activeDtSource?.predictions.find((p) => p.category === selectedCat) ||
    activeDtSource?.predictions[0] ||
    null;

  // Rule delta comparison (exclude contract-wide absence rule R2 only when noting, still show all fired rules)
  const beforeRuleIds = new Set((beforeRuleRes?.flags || []).map((f) => f.rule_id));
  const afterRuleIds = new Set((afterRuleRes?.flags || []).map((f) => f.rule_id));
  const removedRuleIds = [...beforeRuleIds].filter((id) => !afterRuleIds.has(id));
  const addedRuleIds = [...afterRuleIds].filter((id) => !beforeRuleIds.has(id));

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      {/* Header & Preset Bar */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-serif text-xl font-bold tracking-tight text-slate-950">
              What-If Clause Comparator
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Edit a clause side-by-side to inspect word diffs, before/after predictions across MLP,
              Decision Tree, and Keyword Baseline, and how symbolic rules R1–R10 respond.{" "}
              <strong className="text-slate-800">{DISCLAIMER_TEXT}</strong>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              defaultValue=""
              onChange={(e) => {
                const ex = EXAMPLE_CLAUSES.find((item) => item.label === e.target.value);
                if (ex) {
                  setOriginalText(ex.text);
                  setEditedText(ex.text);
                  runComparison(ex.text, ex.text, useHeadings);
                }
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-slate-900 focus:outline-none"
            >
              <option value="" disabled>
                Load Example Clause...
              </option>
              {EXAMPLE_CLAUSES.map((ex) => (
                <option key={ex.label} value={ex.label}>
                  {ex.label}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => {
                setOriginalText(DEFAULT_ORIGINAL);
                setEditedText(DEFAULT_EDITED);
                runComparison(DEFAULT_ORIGINAL, DEFAULT_EDITED, useHeadings);
              }}
              className="rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100 transition"
            >
              Demo: 15d → 30d Notice
            </button>
          </div>
        </div>

        {/* Side-by-Side Original vs Edited Clause */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-800 uppercase tracking-wider">
                Original Clause (Before)
              </span>
              <span className="font-mono text-[11px] text-slate-500">
                {originalText.length.toLocaleString()} / {MAX_CLAUSE_CHARS.toLocaleString()}
              </span>
            </div>
            <textarea
              value={originalText}
              onChange={(e) => setOriginalText(e.target.value)}
              rows={4}
              maxLength={MAX_CLAUSE_CHARS}
              placeholder="Enter original clause..."
              className="w-full rounded-xl border border-slate-300 bg-slate-50/70 p-3.5 font-serif text-sm leading-6 text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/10 transition"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-800 uppercase tracking-wider">
                Edited Clause (After)
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setEditedText(originalText)}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-950"
                  title="Reset edited clause to original"
                >
                  <RotateCcw className="h-3 w-3" />
                  Reset
                </button>
                <span className="font-mono text-[11px] text-slate-500">
                  {editedText.length.toLocaleString()} / {MAX_CLAUSE_CHARS.toLocaleString()}
                </span>
              </div>
            </div>
            <textarea
              value={editedText}
              onChange={(e) => setEditedText(e.target.value)}
              rows={4}
              maxLength={MAX_CLAUSE_CHARS}
              placeholder="Modify wording here to test what-if changes..."
              className="w-full rounded-xl border border-slate-300 bg-white p-3.5 font-serif text-sm leading-6 text-slate-900 focus:border-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/10 transition"
            />
          </div>
        </div>

        {/* Word-Level Diff Strip */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/80 px-4 py-3 space-y-1.5">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-600">
            <span>Word Diff (Original → Edited)</span>
            <span className="normal-case font-normal text-slate-500">
              {hasChanges ? "Red = removed · Green = added" : "No wording changes yet"}
            </span>
          </div>
          <p className="font-serif text-sm leading-7 text-slate-800">
            {wordDiff.map((tok, idx) => {
              if (tok.type === "del") {
                return (
                  <React.Fragment key={idx}>
                    <del className="rounded bg-rose-100 px-1 py-0.5 text-rose-900 decoration-rose-500">
                      {tok.word}
                    </del>{" "}
                  </React.Fragment>
                );
              }
              if (tok.type === "add") {
                return (
                  <React.Fragment key={idx}>
                    <ins className="rounded bg-emerald-100 px-1 py-0.5 text-emerald-950 font-semibold no-underline">
                      {tok.word}
                    </ins>{" "}
                  </React.Fragment>
                );
              }
              return <React.Fragment key={idx}>{tok.word} </React.Fragment>;
            })}
          </p>
        </div>

        {/* Action Row */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={useHeadings}
              onChange={(e) => setUseHeadings(e.target.checked)}
              className="rounded border-slate-300 text-slate-900 focus:ring-slate-900"
            />
            <span>Include heading text</span>
          </label>

          <button
            type="button"
            disabled={loading}
            onClick={() => runComparison()}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 transition"
          >
            <span>{loading ? "Comparing..." : "Run Before / After Comparison"}</span>
            {!loading && <ArrowRight className="h-4 w-4" />}
          </button>
        </div>

        {error && (
          <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {beforeClauseRes && afterClauseRes && (
        <div className="space-y-5">
          {/* 1. Before / After Verdict Cards for All 3 Models */}
          <section className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
            {[
              {
                title: "MLP (Primary)",
                before: beforeClauseRes.mlp_predicted_categories,
                after: afterClauseRes.mlp_predicted_categories,
              },
              {
                title: "Decision Tree",
                before: beforeClauseRes.dt_predicted_categories,
                after: afterClauseRes.dt_predicted_categories,
              },
              {
                title: "Keyword Baseline",
                before: beforeClauseRes.baseline_predicted_categories,
                after: afterClauseRes.baseline_predicted_categories,
              },
            ].map((card) => (
              <div
                key={card.title}
                className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-3"
              >
                <div className="text-xs font-bold uppercase tracking-wider text-slate-600">
                  {card.title}
                </div>
                <div className="space-y-2">
                  <div>
                    <div className="text-[11px] font-semibold text-slate-500 mb-1">Before</div>
                    <VerdictBadges items={card.before} />
                  </div>
                  <div className="pt-2 border-t border-slate-100">
                    <div className="text-[11px] font-semibold text-slate-500 mb-1">After</div>
                    <VerdictBadges items={card.after} />
                  </div>
                </div>
              </div>
            ))}
          </section>

          {/* 2. Symbolic Rule-Engine Trace Panel (SEPARATE from Decision Tree Word-Feature Path) */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Scale className="h-4 w-4 text-slate-800" />
                <div>
                  <h3 className="text-sm font-bold text-slate-950">
                    Symbolic Rule-Engine Trace (Extracted Facts & Rules R1–R10)
                  </h3>
                  <p className="text-xs text-slate-600">
                    Forward-chaining symbolic rules evaluated on MLP clause predictions + regex-extracted
                    facts (independent of Decision Tree word-feature splits).
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                {removedRuleIds.length > 0 && (
                  <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-800">
                    No flag now: {removedRuleIds.join(", ")}
                  </span>
                )}
                {addedRuleIds.length > 0 && (
                  <span className="rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 font-semibold text-rose-800">
                    Newly triggered: {addedRuleIds.join(", ")}
                  </span>
                )}
                {removedRuleIds.length === 0 && addedRuleIds.length === 0 && (
                  <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-medium text-slate-600">
                    Same rules fired
                  </span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {[
                { label: "Before (Original Clause)", res: beforeRuleRes },
                { label: "After (Edited Clause)", res: afterRuleRes },
              ].map((side) => {
                const factsList = formatFactsSummary(side.res?.facts);
                const flags = side.res?.flags || [];
                return (
                  <div
                    key={side.label}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-3"
                  >
                    <div className="text-xs font-bold text-slate-900">{side.label}</div>

                    {/* Extracted Facts */}
                    <div className="grid grid-cols-2 gap-2">
                      {factsList.map((f) => (
                        <div
                          key={f.label}
                          className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                            f.found
                              ? "border-amber-200 bg-amber-50/70 text-slate-950"
                              : "border-slate-200 bg-white text-slate-500"
                          }`}
                        >
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                            {f.label}
                          </div>
                          <div className={f.found ? "font-bold text-slate-950" : "italic"}>
                            {f.value}
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Fired Rules */}
                    <div className="space-y-2">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                        Fired Rules
                      </div>
                      {flags.length === 0 ? (
                        <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-600">
                          <span className="font-semibold text-slate-800">No flag</span> — no rules
                          fired.
                        </div>
                      ) : (
                        flags.map((flag) => {
                          const meta = RULE_META[flag.rule_id] || {
                            title: flag.flag_name,
                            severity: "info",
                          };
                          const isReview = meta.severity === "review";
                          return (
                            <div
                              key={flag.rule_id}
                              className={`rounded-lg border bg-white p-2.5 space-y-1 border-l-4 ${
                                isReview
                                  ? "border-slate-200 border-l-rose-500"
                                  : "border-slate-200 border-l-sky-500"
                              }`}
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-bold text-slate-900">
                                  <span className="font-mono text-slate-500 mr-1.5">
                                    {flag.rule_id}
                                  </span>
                                  {meta.title}
                                </span>
                                <span
                                  className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                    isReview
                                      ? "bg-rose-100 text-rose-800"
                                      : "bg-sky-100 text-sky-900"
                                  }`}
                                >
                                  {isReview ? "Review recommended" : "Informational"}
                                </span>
                              </div>
                              <div className="font-mono text-[11px] text-slate-600">
                                Pass {flag.iteration} · facts: [{flag.facts_used.join(", ")}]
                              </div>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="text-[11px] text-slate-500">
              Note: Absence rule R2 (No Governing Law Specified) fires whenever a single clause
              contains no governing-law text, because single-clause evaluation has no other clauses.
            </p>
          </section>

          {/* 3. All 10 Categories Before/After Table */}
          <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
            <div className="border-b border-slate-200 bg-slate-50/80 px-5 py-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                All 10 CUAD Categories — Before vs. After (Click a row to inspect Decision Tree word
                splits)
              </h3>
              <span className="text-xs text-slate-500">Sorted by After MLP confidence</span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 bg-white">
                    <th className="py-2.5 pl-5 pr-3 font-semibold">Category</th>
                    <th className="py-2.5 px-3 font-semibold">MLP Prob (Before → After)</th>
                    <th className="py-2.5 px-3 font-semibold">Thr.</th>
                    <th className="py-2.5 px-3 font-semibold">MLP</th>
                    <th className="py-2.5 px-3 font-semibold">Tree</th>
                    <th className="py-2.5 pl-3 pr-5 font-semibold">Baseline</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {afterClauseRes.predictions.map((row) => {
                    const prev = beforeMap[row.category];
                    const isSelected = activeDtPrediction?.category === row.category;
                    const deltaPct = prev ? (row.mlp_prob - prev.mlp_prob) * 100 : 0;

                    return (
                      <tr
                        key={row.category}
                        onClick={() => setSelectedCat(row.category)}
                        title={CATEGORY_DESCRIPTIONS[row.category] || row.category}
                        className={`cursor-pointer transition ${
                          isSelected ? "bg-slate-100/90" : "hover:bg-slate-50"
                        }`}
                      >
                        <td className="py-2.5 pl-5 pr-3 font-semibold text-slate-900">
                          {row.category}
                        </td>
                        <td className="py-2.5 px-3 font-mono">
                          <span className="text-slate-500">
                            {prev ? `${(prev.mlp_prob * 100).toFixed(1)}%` : "—"}
                          </span>
                          <span className="mx-1.5 text-slate-400">→</span>
                          <span className="font-bold text-slate-950">
                            {(row.mlp_prob * 100).toFixed(1)}%
                          </span>
                          {Math.abs(deltaPct) >= 0.5 && (
                            <span
                              className={`ml-1.5 text-[11px] font-semibold ${
                                deltaPct > 0 ? "text-emerald-700" : "text-rose-700"
                              }`}
                            >
                              ({deltaPct > 0 ? "+" : ""}
                              {deltaPct.toFixed(1)})
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 font-mono text-slate-500">
                          {(row.mlp_threshold * 100).toFixed(0)}%
                        </td>
                        <td className="py-2.5 px-3 font-semibold">
                          <span className={prev?.mlp_pred ? "text-emerald-700" : "text-slate-400"}>
                            {prev?.mlp_pred ? "Yes" : "No"}
                          </span>
                          <span className="mx-1 text-slate-400">→</span>
                          <span className={row.mlp_pred ? "text-emerald-700" : "text-slate-400"}>
                            {row.mlp_pred ? "Yes" : "No"}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-semibold">
                          <span className={prev?.dt_pred ? "text-emerald-700" : "text-slate-400"}>
                            {prev?.dt_pred ? "Yes" : "No"}
                          </span>
                          <span className="mx-1 text-slate-400">→</span>
                          <span className={row.dt_pred ? "text-emerald-700" : "text-slate-400"}>
                            {row.dt_pred ? "Yes" : "No"}
                          </span>
                        </td>
                        <td className="py-2.5 pl-3 pr-5 font-semibold">
                          <span
                            className={prev?.baseline_pred ? "text-emerald-700" : "text-slate-400"}
                          >
                            {prev?.baseline_pred ? "Yes" : "No"}
                          </span>
                          <span className="mx-1 text-slate-400">→</span>
                          <span className={row.baseline_pred ? "text-emerald-700" : "text-slate-400"}>
                            {row.baseline_pred ? "Yes" : "No"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* 4. Decision Tree Word-Feature Path (Explicitly Separate from Symbolic Rule Trace) */}
          {activeDtPrediction && (
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <GitFork className="h-4 w-4 text-slate-700" />
                  <div>
                    <h3 className="text-sm font-bold text-slate-900">
                      Decision Tree Word-Feature Path — {activeDtPrediction.category}
                    </h3>
                    <p className="text-[11px] text-slate-600">
                      Binary word-presence splits learned by the Decision Tree classifier (separate
                      from the symbolic R1–R10 rule engine above).
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setDtSide("before")}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${
                        dtSide === "before"
                          ? "bg-slate-900 text-white"
                          : "text-slate-700 hover:text-slate-950"
                      }`}
                    >
                      Before
                    </button>
                    <button
                      type="button"
                      onClick={() => setDtSide("after")}
                      className={`rounded-md px-2.5 py-1 font-semibold transition ${
                        dtSide === "after"
                          ? "bg-slate-900 text-white"
                          : "text-slate-700 hover:text-slate-950"
                      }`}
                    >
                      After
                    </button>
                  </div>
                  <span className="font-mono text-xs text-slate-500">
                    Leaf p = {(activeDtPrediction.dt_path.leaf_prob * 100).toFixed(1)}% · Thr ={" "}
                    {(activeDtPrediction.dt_threshold * 100).toFixed(0)}% · n ={" "}
                    {activeDtPrediction.dt_path.leaf_samples}
                  </span>
                </div>
              </div>

              <p className="text-xs text-slate-600">
                {CATEGORY_DESCRIPTIONS[activeDtPrediction.category]}
              </p>

              <div className="flex flex-wrap items-center gap-1.5">
                {activeDtPrediction.dt_path.steps.map((step, i) => (
                  <React.Fragment key={i}>
                    <span
                      className={`rounded-lg border px-2.5 py-1 font-mono text-xs ${
                        step.present
                          ? "border-slate-900 bg-slate-900 text-white font-semibold"
                          : "border-slate-200 bg-slate-50 text-slate-600"
                      }`}
                    >
                      {step.condition}
                    </span>
                    {i < activeDtPrediction.dt_path.steps.length - 1 && (
                      <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
                    )}
                  </React.Fragment>
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
