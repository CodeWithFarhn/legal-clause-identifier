import React, { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, FileSearch, FlaskConical, Scale, ShieldCheck } from "lucide-react";
import { fetchHealth, fetchSamples } from "./api";
import ContractAnalyzer from "./components/ContractAnalyzer";
import ClausePlayground from "./components/ClausePlayground";

export default function App() {
  const [tab, setTab] = useState("contract");
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [bootError, setBootError] = useState("");

  useEffect(() => {
    Promise.all([fetchHealth(), fetchSamples()])
      .then(([h, s]) => {
        setHealth(h);
        setSamples(s.samples || []);
      })
      .catch((err) => setBootError(err.message));
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Editorial Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 text-amber-400 shadow-sm">
              <Scale className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-900">
                LexTrace · Legal Document Reasoning
              </h1>
              <p className="text-[11px] text-slate-500 hidden sm:block">
                Explainable Clause Classification & Forward-Chaining Rule Engine (CSL-441)
              </p>
            </div>
          </div>

          {/* Tab Switcher */}
          <nav className="flex items-center rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setTab("contract")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                tab === "contract"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <FileSearch className="h-3.5 w-3.5" />
              Contract Analyzer
            </button>
            <button
              type="button"
              onClick={() => setTab("clause")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                tab === "clause"
                  ? "bg-white text-slate-900 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5" />
              Single-Clause Playground
            </button>
          </nav>

          {/* Integrity Status Pill */}
          <div className="hidden md:flex items-center gap-2">
            {health?.models_verified && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-[11px] font-semibold text-emerald-800">
                <ShieldCheck className="h-3.5 w-3.5" />
                SHA-256 Verified
              </span>
            )}
            {health && (
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                  health.swipl_available
                    ? "bg-sky-50 border-sky-200 text-sky-800"
                    : "bg-slate-100 border-slate-200 text-slate-500"
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {health.swipl_available ? "SWI-Prolog Ready" : "Prolog Offline"}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Mandatory Safety & Segmentation Notice Banner */}
      <div className="border-b border-amber-200/80 bg-amber-50/70">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-950">
          <div className="flex items-center gap-2 font-semibold">
            <AlertCircle className="h-4 w-4 text-amber-700 shrink-0" />
            <span>Informational flags only — not legal advice.</span>
          </div>
          <span className="text-amber-800">
            Note: Pasted or uploaded contracts may segment differently from CUAD training contracts.
          </span>
        </div>
      </div>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 sm:px-6 py-6">
        {bootError ? (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800">
            <strong>Backend unavailable:</strong> {bootError}
          </div>
        ) : tab === "contract" ? (
          <ContractAnalyzer
            samples={samples}
            swiplAvailable={Boolean(health?.swipl_available)}
          />
        ) : (
          <ClausePlayground />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 text-center text-[11px] text-slate-400">
        LexTrace Demo App (v1) · Informational flags only — not legal advice · Uploaded text is never stored or logged.
      </footer>
    </div>
  );
}
