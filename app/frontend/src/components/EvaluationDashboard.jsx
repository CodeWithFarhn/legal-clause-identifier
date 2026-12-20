import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  FileCheck2,
  Info,
  Scale,
  ShieldCheck,
} from "lucide-react";
import { fetchEvaluation } from "../api";
import { RULE_META } from "../constants";

const DISCLAIMER_TEXT = "Informational flags only — not legal advice.";

function pct(val) {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function dec4(val) {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return val.toFixed(4);
}

function decisionBadge(decision) {
  const lower = (decision || "").toLowerCase();
  if (lower.startsWith("keep") || lower.startsWith("freeze")) {
    return "bg-emerald-50 text-emerald-800 border-emerald-200";
  }
  if (lower.startsWith("reject")) {
    return "bg-slate-100 text-slate-600 border-slate-200";
  }
  return "bg-sky-50 text-sky-900 border-sky-200";
}

export default function EvaluationDashboard() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [headingMode, setHeadingMode] = useState("no_headings"); // "no_headings" | "with_headings"
  const [level, setLevel] = useState("clause"); // "clause" | "contract"

  useEffect(() => {
    let active = true;
    fetchEvaluation()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="mx-auto max-w-6xl rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
        Loading locked evaluation reports...
      </div>
    );
  }

  if (error || !data?.test_evaluation) {
    return (
      <div className="mx-auto max-w-6xl rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        <strong>Unable to load evaluation reports:</strong> {error || "Missing report data."}
      </div>
    );
  }

  const te = data.test_evaluation;
  const experiments = data.experiments || [];
  const classifiers = te.classifiers || {};

  const mlpKey = `mlp_${headingMode}`;
  const dtKey = `decision_tree_${headingMode}`;
  const baseKey = `baseline_${headingMode}`;
  const macroKey = level === "clause" ? "macro_clause" : "macro_contract";

  const mlpNoHead = classifiers.mlp_no_headings;
  const categories = Object.keys(classifiers[mlpKey]?.per_category || {});

  const modelRows = [
    { id: "mlp", label: "MLP (Primary)", metrics: classifiers[mlpKey]?.[macroKey] },
    { id: "dt", label: "Decision Tree (DT_A3)", metrics: classifiers[dtKey]?.[macroKey] },
    { id: "base", label: "Keyword Baseline", metrics: classifiers[baseKey]?.[macroKey] },
  ];

  const rulesMlp = te.rules_mlp_no_headings_vs_gold;
  const rulesDt = te.rules_dt_no_headings_vs_gold;
  const ruleIds = Object.keys(rulesMlp?.per_rule || {});

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-serif text-2xl font-bold tracking-tight text-slate-950">
            Evaluation Results & Methodology
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Read-only snapshot served directly from locked{" "}
            <code className="font-mono">reports/test_evaluation.json</code> and{" "}
            <code className="font-mono">reports/experiments.csv</code> ·{" "}
            <strong className="text-slate-800">{data.disclaimer || DISCLAIMER_TEXT}</strong>
          </p>
        </div>
        <span className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-mono text-[11px] text-slate-600">
          Evaluated: {te.timestamp_utc}
        </span>
      </div>

      {/* KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600">
            <span>Primary MLP (No Headings)</span>
            <BarChart3 className="h-4 w-4 text-slate-700" />
          </div>
          <div className="text-2xl font-bold tracking-tight text-slate-950">
            {pct(mlpNoHead?.macro_clause?.f1)}
            <span className="text-sm font-semibold text-slate-500 ml-1.5">clause F1</span>
          </div>
          <div className="text-xs text-slate-600 font-mono">
            Contract F1: {pct(mlpNoHead?.macro_contract?.f1)} ({dec4(mlpNoHead?.macro_clause?.f1)} /{" "}
            {dec4(mlpNoHead?.macro_contract?.f1)})
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600">
            <span>SWI-Prolog Agreement</span>
            <Scale className="h-4 w-4 text-emerald-700" />
          </div>
          <div className="text-2xl font-bold tracking-tight text-emerald-700">
            {te.prolog_test_mlp?.agreement_pct?.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-600">
            {te.prolog_test_mlp?.agreed} / {te.prolog_test_mlp?.contracts_checked} test contracts
            (gold &amp; MLP)
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600">
            <span>Explanation Completeness</span>
            <FileCheck2 className="h-4 w-4 text-sky-700" />
          </div>
          <div className="text-2xl font-bold tracking-tight text-slate-950">
            {te.explainability_test_mlp?.complete_pct?.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-600">
            {te.explainability_test_mlp?.complete_flags} /{" "}
            {te.explainability_test_mlp?.total_flags} flags with rule ID, text &amp; facts
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm space-y-1">
          <div className="flex items-center justify-between text-xs font-medium text-slate-600">
            <span>Locked Test Split</span>
            <ShieldCheck className="h-4 w-4 text-slate-700" />
          </div>
          <div className="text-2xl font-bold tracking-tight text-slate-950">
            {te.test_contracts}
            <span className="text-sm font-semibold text-slate-500 ml-1.5">contracts</span>
          </div>
          <div
            className="text-xs text-slate-600 font-mono truncate"
            title={`Split SHA-256: ${te.split_sha256}\nManifest SHA-256: ${te.manifest_sha256}`}
          >
            {te.test_clauses?.toLocaleString()} clauses · sha:{te.split_sha256?.slice(0, 8)}
          </div>
        </div>
      </section>

      {/* Why Macro-F1 Callout */}
      <section className="rounded-2xl border border-amber-200 bg-amber-50/70 px-5 py-4 flex items-start gap-3">
        <Info className="h-4 w-4 text-amber-800 mt-0.5 shrink-0" />
        <div className="text-xs text-amber-950 leading-relaxed space-y-1">
          <div className="font-bold">Why Macro-F1 instead of raw accuracy?</div>
          <p className="text-amber-900/90">
            In CUAD, <strong>94.5%</strong> of clauses (52,485 / 55,559) carry no key legal label.
            A trivial model predicting &ldquo;no clause&rdquo; everywhere would score 94.5% accuracy
            while missing every contract provision. Following the project proposal, all models are
            evaluated on <strong>Precision, Recall, and Macro-F1</strong> across all 10 categories
            on a contract-grouped 70/15/15 split (0 contract overlap).
          </p>
        </div>
      </section>

      {/* Model Comparison with Heading & Level Toggles */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-950">
              Classifier Comparison (Locked Test Set)
            </h3>
            <p className="text-xs text-slate-600">
              Compare with and without clause headings to audit heading leakage.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
              <button
                type="button"
                onClick={() => setHeadingMode("no_headings")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  headingMode === "no_headings"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-950"
                }`}
              >
                No Headings
              </button>
              <button
                type="button"
                onClick={() => setHeadingMode("with_headings")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  headingMode === "with_headings"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-950"
                }`}
              >
                With Headings
              </button>
            </div>

            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1 text-xs">
              <button
                type="button"
                onClick={() => setLevel("clause")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  level === "clause"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-950"
                }`}
              >
                Clause-level
              </button>
              <button
                type="button"
                onClick={() => setLevel("contract")}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  level === "contract"
                    ? "bg-slate-900 text-white"
                    : "text-slate-700 hover:text-slate-950"
                }`}
              >
                Contract-level
              </button>
            </div>
          </div>
        </div>

        {/* Visual Bars + Exact P / R / F1 */}
        <div className="space-y-3">
          {modelRows.map((m) => {
            const f1 = m.metrics?.f1 ?? 0;
            return (
              <div key={m.id} className="space-y-1">
                <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                  <span className="font-bold text-slate-900">{m.label}</span>
                  <span className="font-mono text-slate-700">
                    P: <strong>{pct(m.metrics?.precision)}</strong> · R:{" "}
                    <strong>{pct(m.metrics?.recall)}</strong> · Macro-F1:{" "}
                    <strong className="text-slate-950">{pct(f1)}</strong>{" "}
                    <span className="text-slate-400">({dec4(f1)})</span>
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      m.id === "mlp"
                        ? "bg-slate-900"
                        : m.id === "dt"
                        ? "bg-sky-600"
                        : "bg-slate-400"
                    }`}
                    style={{ width: `${Math.min(100, f1 * 100)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Per-Category Table (All 10 CUAD Categories) */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="border-b border-slate-200 bg-slate-50/80 px-5 py-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-950">
            Per-Category Performance ({headingMode === "no_headings" ? "No Headings" : "With Headings"} ·{" "}
            {level === "clause" ? "Clause-level" : "Contract-level"})
          </h3>
          <span className="text-xs text-slate-500">All 10 CUAD categories · Test set</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600 bg-white">
                <th className="py-2.5 pl-5 pr-3 font-semibold">Category</th>
                <th className="py-2.5 px-3 font-semibold">MLP P / R / F1</th>
                <th className="py-2.5 px-3 font-semibold">Decision Tree P / R / F1</th>
                <th className="py-2.5 pl-3 pr-5 font-semibold">Baseline P / R / F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {categories.map((cat) => {
                const mMlp = classifiers[mlpKey]?.per_category?.[cat]?.[level];
                const mDt = classifiers[dtKey]?.per_category?.[cat]?.[level];
                const mBase = classifiers[baseKey]?.per_category?.[cat]?.[level];
                return (
                  <tr key={cat} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pl-5 pr-3 font-sans font-semibold text-slate-900">
                      {cat}
                    </td>
                    <td className="py-2.5 px-3 text-slate-800">
                      {pct(mMlp?.precision)} / {pct(mMlp?.recall)} /{" "}
                      <strong className="text-slate-950">{pct(mMlp?.f1)}</strong>
                    </td>
                    <td className="py-2.5 px-3 text-slate-700">
                      {pct(mDt?.precision)} / {pct(mDt?.recall)} /{" "}
                      <strong className="text-slate-900">{pct(mDt?.f1)}</strong>
                    </td>
                    <td className="py-2.5 pl-3 pr-5 text-slate-600">
                      {pct(mBase?.precision)} / {pct(mBase?.recall)} / {pct(mBase?.f1)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Rule Engine Propagation (Gold vs. Predicted) */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="border-b border-slate-200 bg-slate-50/80 px-5 py-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-950">
              Rule-Engine Error Propagation (Gold Labels vs. Predicted Labels)
            </h3>
            <p className="text-xs text-slate-600">
              Evaluated on no-headings predictions: MLP Macro-F1{" "}
              <strong className="font-mono text-slate-900">
                {pct(rulesMlp?.macro?.f1)}
              </strong>{" "}
              (P {pct(rulesMlp?.macro?.precision)} / R {pct(rulesMlp?.macro?.recall)}) vs. Decision
              Tree Macro-F1{" "}
              <strong className="font-mono text-slate-900">
                {pct(rulesDt?.macro?.f1)}
              </strong>
              .
            </p>
          </div>
          <span className="text-xs text-slate-500">Rules R1–R10 · 77 test contracts</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600 bg-white">
                <th className="py-2.5 pl-5 pr-3 font-semibold">Rule</th>
                <th className="py-2.5 px-3 font-semibold">Gold Fired</th>
                <th className="py-2.5 px-3 font-semibold">MLP Fired (P / R / F1)</th>
                <th className="py-2.5 pl-3 pr-5 font-semibold">Decision Tree Fired (P / R / F1)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {ruleIds.map((rid) => {
                const rm = rulesMlp?.per_rule?.[rid];
                const rd = rulesDt?.per_rule?.[rid];
                const meta = RULE_META[rid];
                return (
                  <tr key={rid} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pl-5 pr-3 font-sans">
                      <span className="font-mono font-bold text-slate-500 mr-1.5">{rid}</span>
                      <span className="font-semibold text-slate-900">
                        {meta?.title || rm?.flag_name}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-slate-800">{rm?.gold_fired ?? "—"}</td>
                    <td className="py-2.5 px-3 text-slate-800">
                      {rm?.pred_fired ?? "—"} ({pct(rm?.precision)} / {pct(rm?.recall)} /{" "}
                      <strong className="text-slate-950">{pct(rm?.f1)}</strong>)
                    </td>
                    <td className="py-2.5 pl-3 pr-5 text-slate-700">
                      {rd?.pred_fired ?? "—"} ({pct(rd?.precision)} / {pct(rd?.recall)} /{" "}
                      <strong>{pct(rd?.f1)}</strong>)
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Budgeted Experiment Log (Validation Only) */}
      <section className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="border-b border-slate-200 bg-slate-50/80 px-5 py-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-950">
              Budgeted Improvement Log (Validation Set Only)
            </h3>
            <p className="text-xs text-slate-600">
              One change at a time from <code className="font-mono">reports/experiments.csv</code>;
              changes gaining under 1 point or hurting macro-F1 (including LEDGAR) were rejected.
            </p>
          </div>
          <span className="text-xs text-slate-500">{experiments.length} logged runs</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600 bg-white">
                <th className="py-2.5 pl-5 pr-2 font-semibold">Run</th>
                <th className="py-2.5 px-2 font-semibold">Model</th>
                <th className="py-2.5 px-2 font-semibold">Headings</th>
                <th className="py-2.5 px-2 font-semibold">LEDGAR</th>
                <th className="py-2.5 px-2 font-semibold">What Changed</th>
                <th className="py-2.5 px-2 font-semibold">Val Clause F1</th>
                <th className="py-2.5 px-2 font-semibold">Val Contract F1</th>
                <th className="py-2.5 pl-2 pr-5 font-semibold">Decision</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {experiments.map((row) => (
                <tr key={row.iteration} className="hover:bg-slate-50/70">
                  <td className="py-2 pl-5 pr-2 font-mono font-bold text-slate-900">
                    {row.iteration}
                  </td>
                  <td className="py-2 px-2 text-slate-700">{row.model_family}</td>
                  <td className="py-2 px-2 font-mono text-[11px] text-slate-600">
                    {row.heading_mode}
                  </td>
                  <td className="py-2 px-2 font-mono text-[11px] text-slate-600">{row.ledgar}</td>
                  <td className="py-2 px-2 text-slate-800 max-w-xs">{row.what_changed}</td>
                  <td className="py-2 px-2 font-mono font-semibold text-slate-950">
                    {typeof row.val_macro_f1 === "number" ? pct(row.val_macro_f1) : row.val_macro_f1}
                  </td>
                  <td className="py-2 px-2 font-mono text-slate-700">
                    {typeof row.val_contract_macro_f1 === "number"
                      ? pct(row.val_contract_macro_f1)
                      : row.val_contract_macro_f1}
                  </td>
                  <td className="py-2 pl-2 pr-5">
                    <span
                      className={`inline-block rounded-full border px-2 py-0.5 text-[11px] font-semibold ${decisionBadge(
                        row.decision
                      )}`}
                    >
                      {row.decision}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Honest Limitations & Notice */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm flex flex-wrap items-start justify-between gap-4 text-xs text-slate-700">
        <div className="space-y-1 max-w-3xl">
          <div className="flex items-center gap-1.5 font-bold text-slate-900">
            <AlertCircle className="h-4 w-4 text-slate-700" />
            Honest Scope &amp; Limitations
          </div>
          <p className="leading-relaxed">
            Rare categories (such as <em>Uncapped Liability</em> and{" "}
            <em>Notice Period To Terminate Renewal</em>) have fewer training spans; LEDGAR
            supplementation was tested and rejected due to label-scope mismatch on{" "}
            <em>Anti-Assignment</em>; symbolic rules R1–R10 are transparent review checklists, not
            legal judgements; and <code className="font-mono">reports/manual_check_template.csv</code>{" "}
            is reserved for human verification.
          </p>
        </div>
        <div className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-semibold text-emerald-900">
          <CheckCircle2 className="h-4 w-4 text-emerald-700" />
          {data.disclaimer || DISCLAIMER_TEXT}
        </div>
      </section>
    </div>
  );
}
