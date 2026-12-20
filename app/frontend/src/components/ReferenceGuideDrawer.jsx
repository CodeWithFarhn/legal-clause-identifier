import React, { useEffect, useMemo, useState } from "react";
import { Search, X } from "lucide-react";
import { CATEGORY_GUIDE, RULE_META } from "../constants";

export default function ReferenceGuideDrawer({ onClose }) {
  const [section, setSection] = useState("categories"); // "categories" | "rules"
  const [query, setQuery] = useState("");

  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  const normalizedQuery = query.trim().toLowerCase();

  const filteredCategories = useMemo(() => {
    if (!normalizedQuery) return CATEGORY_GUIDE;
    return CATEGORY_GUIDE.filter((item) => {
      const haystack = [
        item.num,
        item.name,
        item.definition,
        item.example,
        item.whatReviewersCheck,
        ...(item.relatedRules || []),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return haystack.includes(normalizedQuery);
    });
  }, [normalizedQuery]);

  const filteredRules = useMemo(() => {
    const entries = Object.entries(RULE_META);
    if (!normalizedQuery) return entries;
    return entries.filter(([ruleId, meta]) => {
      const haystack = [
        ruleId,
        meta.title,
        meta.plainWhy,
        meta.condition,
        meta.severity === "review" ? "review recommended" : "informational",
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return haystack.includes(normalizedQuery);
    });
  }, [normalizedQuery]);

  function handleJumpToRule(ruleId) {
    setSection("rules");
    setQuery(ruleId);
  }

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 backdrop-blur-xs"
      onClick={onClose}
    >
      <aside
        className="w-full max-w-xl bg-white h-full shadow-2xl border-l border-slate-200 flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-6 pt-5 pb-4 border-b border-slate-200 space-y-3.5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="font-serif text-2xl font-bold text-slate-900 tracking-tight">
                Reference Guide
              </h2>
              <p className="mt-0.5 text-xs text-slate-600">
                CUAD clause category descriptions and forward-chaining symbolic rules (R1–R10).
              </p>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 transition"
              title="Close guide (Esc)"
            >
              <X className="h-5 w-5" />
            </button>
          </div>

          {/* Live Search Input */}
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search CUAD categories, keywords, or rules (e.g. R3, liability, notice)..."
              className="w-full rounded-xl border border-slate-300 bg-slate-50/70 pl-9 pr-9 py-2 text-xs text-slate-900 placeholder:text-slate-500 focus:border-slate-900 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/10 transition"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-slate-400 hover:text-slate-800"
                title="Clear search"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {/* Segmented Switcher */}
          <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1">
            <button
              type="button"
              onClick={() => setSection("categories")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                section === "categories"
                  ? "bg-slate-900 text-white shadow-xs"
                  : "text-slate-700 hover:text-slate-950"
              }`}
            >
              CUAD Categories ({filteredCategories.length})
            </button>
            <button
              type="button"
              onClick={() => setSection("rules")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                section === "rules"
                  ? "bg-slate-900 text-white shadow-xs"
                  : "text-slate-700 hover:text-slate-950"
              }`}
            >
              Symbolic Rules ({filteredRules.length})
            </button>
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto px-6 py-4 divide-y divide-slate-200">
          {section === "categories" ? (
            filteredCategories.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                No CUAD categories match &ldquo;{query}&rdquo;.
              </div>
            ) : (
              filteredCategories.map((item) => (
                <div key={item.num} className="py-4 first:pt-1 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-baseline gap-2">
                      <span className="font-mono text-xs font-bold text-slate-500">
                        {item.num}.
                      </span>
                      <h3 className="text-sm font-bold text-slate-900">{item.name}</h3>
                    </div>
                    {item.relatedRules?.length > 0 && (
                      <div className="flex items-center gap-1">
                        {item.relatedRules.map((rid) => (
                          <button
                            key={rid}
                            type="button"
                            onClick={() => handleJumpToRule(rid)}
                            className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-700 hover:border-slate-900 hover:bg-slate-900 hover:text-white transition"
                            title={`Inspect ${rid} in Symbolic Rules`}
                          >
                            {rid}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <p className="text-sm leading-relaxed text-slate-800">{item.definition}</p>
                  {item.example && (
                    <p className="rounded-lg bg-slate-50 border border-slate-200 px-3 py-2 font-serif text-xs italic text-slate-700">
                      {item.example}
                    </p>
                  )}
                  <p className="text-xs leading-relaxed text-slate-600">
                    <strong className="text-slate-800">What reviewers check:</strong>{" "}
                    {item.whatReviewersCheck}
                  </p>
                </div>
              ))
            )
          ) : filteredRules.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              No symbolic rules match &ldquo;{query}&rdquo;.
            </div>
          ) : (
            filteredRules.map(([ruleId, meta]) => {
              const isReview = meta.severity === "review";
              return (
                <div key={ruleId} className="py-4 first:pt-1 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-baseline gap-2">
                      <span className="font-mono text-xs font-bold text-slate-500">{ruleId}.</span>
                      <h3 className="text-sm font-bold text-slate-900">{meta.title}</h3>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                          isReview ? "bg-rose-100 text-rose-800" : "bg-sky-100 text-sky-900"
                        }`}
                      >
                        {isReview ? "Review recommended" : "Informational"}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500">
                        Pass {meta.pass}
                      </span>
                    </div>
                  </div>
                  <p className="text-sm leading-relaxed text-slate-800">{meta.plainWhy}</p>
                  <p className="text-xs text-slate-600">
                    <strong className="text-slate-800">Triggers when:</strong> {meta.condition}
                  </p>
                </div>
              );
            })
          )}
        </div>

        {/* Sticky Footer */}
        <div className="border-t border-slate-200 bg-slate-50 px-6 py-3 text-xs font-medium text-slate-700">
          Informational flags only — not legal advice.
        </div>
      </aside>
    </div>
  );
}
