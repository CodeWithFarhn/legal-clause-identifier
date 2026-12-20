import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  BookOpen,
  CheckCircle2,
  FileSearch,
  FlaskConical,
  Info,
  Scale,
  Settings,
  ShieldCheck,
  X,
} from "lucide-react";
import { fetchHealth, fetchSamples } from "./api";
import ContractAnalyzer from "./components/ContractAnalyzer";
import ClausePlayground from "./components/ClausePlayground";
import EvaluationDashboard from "./components/EvaluationDashboard";
import ReferenceGuideDrawer from "./components/ReferenceGuideDrawer";

function StatusModal({ health, onClose }) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-xs p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-6 shadow-xl space-y-5"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-slate-900" />
            <h2 className="text-base font-bold text-slate-900">System Status & Safety</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Backend Status */}
        <div className="space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Backend Status
          </h3>
          <div className="divide-y divide-slate-100 rounded-xl border border-slate-200 bg-slate-50/50 text-sm">
            <div className="flex items-center justify-between px-4 py-2.5">
              <span className="flex items-center gap-2 text-slate-700">
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                API Health
              </span>
              <span className="font-semibold text-emerald-700">
                {health ? "Online" : "Offline"}
              </span>
            </div>
            <div className="flex items-center justify-between px-4 py-2.5">
              <span className="flex items-center gap-2 text-slate-700">
                <CheckCircle2
                  className={`h-4 w-4 ${
                    health?.models_verified ? "text-emerald-600" : "text-slate-400"
                  }`}
                />
                Models Verified (SHA-256)
              </span>
              <span className="font-semibold text-slate-900">
                {health?.models_verified
                  ? `Yes (${health.verified_files} artifacts)`
                  : "Unverified"}
              </span>
            </div>
            <div className="flex items-center justify-between px-4 py-2.5">
              <span className="flex items-center gap-2 text-slate-700">
                <CheckCircle2
                  className={`h-4 w-4 ${
                    health?.swipl_available ? "text-emerald-600" : "text-slate-400"
                  }`}
                />
                SWI-Prolog Available
              </span>
              <span className="font-semibold text-slate-900">
                {health?.swipl_available ? "Yes" : "Not installed"}
              </span>
            </div>
          </div>
        </div>

        {/* Limits & Notes */}
        <div className="space-y-2">
          <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <Info className="h-3.5 w-3.5" />
            Limits & Notes
          </h3>
          <ul className="list-disc pl-5 space-y-1 text-xs text-slate-600">
            <li>
              Input cap: <strong>250,000 characters</strong> (250 KB for `.txt` uploads; 10,000
              chars for single clauses).
            </li>
            <li>
              Pasted or uploaded contracts may segment differently from CUAD training contracts,
              which can affect clause boundaries and downstream flags.
            </li>
          </ul>
        </div>

        {/* Privacy & Disclaimer */}
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 space-y-1.5 text-xs">
          <div className="flex items-center gap-1.5 font-semibold text-amber-950">
            <AlertCircle className="h-4 w-4 text-amber-700 shrink-0" />
            Informational flags only — not legal advice.
          </div>
          <p className="text-amber-900/80">
            Uploaded or pasted text is processed strictly in memory and is never stored on disk
            or logged.
          </p>
        </div>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 transition"
          >
            Back to Analysis
          </button>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("contract");
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [bootError, setBootError] = useState("");
  const [statusOpen, setStatusOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [playgroundSeed, setPlaygroundSeed] = useState(null);

  useEffect(() => {
    Promise.all([fetchHealth(), fetchSamples()])
      .then(([h, s]) => {
        setHealth(h);
        setSamples(s.samples || []);
      })
      .catch((err) => setBootError(err.message));
  }, []);

  function handleSendToPlayground(clauseText) {
    setPlaygroundSeed({ text: clauseText, ts: Date.now() });
    setTab("clause");
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-100 text-slate-900">
      {/* Clean Minimal Header */}
      <header className="sticky top-0 z-20 border-b border-slate-300/80 bg-white/95 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 h-15 py-2.5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Scale className="h-4 w-4" />
            </div>
            <div className="leading-tight">
              <h1 className="text-sm font-bold tracking-tight text-slate-900">LexTrace</h1>
              <p className="text-[11px] text-slate-600 hidden sm:block">
                Explainable Legal Document Reasoning
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-200 bg-slate-100/90 p-1">
            <button
              type="button"
              onClick={() => setTab("contract")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "contract"
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-700 hover:bg-white hover:text-slate-950"
              }`}
            >
              <FileSearch className="h-3.5 w-3.5" />
              Contract Analyzer
            </button>
            <button
              type="button"
              onClick={() => setTab("clause")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "clause"
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-700 hover:bg-white hover:text-slate-950"
              }`}
            >
              <FlaskConical className="h-3.5 w-3.5" />
              What-If Comparator
            </button>
            <button
              type="button"
              onClick={() => setTab("results")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                tab === "results"
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-700 hover:bg-white hover:text-slate-950"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Results
            </button>
            <button
              type="button"
              onClick={() => setGuideOpen(true)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                guideOpen
                  ? "bg-slate-900 text-white shadow-sm"
                  : "text-slate-700 hover:bg-white hover:text-slate-950"
              }`}
            >
              <BookOpen className="h-3.5 w-3.5" />
              Reference Guide
            </button>
          </nav>

          <button
            type="button"
            onClick={() => setStatusOpen(true)}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
            title="System Status & Safety"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health?.models_verified ? "bg-emerald-500" : "bg-amber-500"
              }`}
            />
            <span className="hidden sm:inline">Status</span>
            <Settings className="h-3.5 w-3.5 text-slate-500" />
          </button>
        </div>
      </header>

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
            onSendToPlayground={handleSendToPlayground}
            onOpenGuide={() => setGuideOpen(true)}
          />
        ) : tab === "clause" ? (
          <ClausePlayground seedClause={playgroundSeed} />
        ) : (
          <EvaluationDashboard />
        )}
      </main>

      {/* Persistent Quiet Safety Footer */}
      <footer className="border-t border-slate-300/80 bg-white py-3 px-4">
        <div className="mx-auto max-w-7xl flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
          <span className="font-semibold text-slate-800">
            Informational flags only — not legal advice.
          </span>
          <span>
            Processed in memory (never stored) · Pasted contracts may segment differently from CUAD.
          </span>
        </div>
      </footer>

      {statusOpen && <StatusModal health={health} onClose={() => setStatusOpen(false)} />}
      {guideOpen && <ReferenceGuideDrawer onClose={() => setGuideOpen(false)} />}
    </div>
  );
}
