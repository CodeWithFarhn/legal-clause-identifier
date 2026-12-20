const API_BASE = "";

async function handleJson(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleJson(res);
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/samples`);
  return handleJson(res);
}

export async function fetchEvaluation() {
  const res = await fetch(`${API_BASE}/api/evaluation`);
  return handleJson(res);
}

export async function analyzeContract({ text, model, useHeadings, checkProlog }) {
  const res = await fetch(`${API_BASE}/api/analyze/contract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      model,
      use_headings: useHeadings,
      check_prolog: checkProlog,
    }),
  });
  return handleJson(res);
}

export async function uploadContractFile({ file, model, useHeadings, checkProlog }) {
  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  form.append("use_headings", String(useHeadings));
  form.append("check_prolog", String(checkProlog));
  const res = await fetch(`${API_BASE}/api/analyze/upload`, {
    method: "POST",
    body: form,
  });
  return handleJson(res);
}

export async function analyzeClause({ text, useHeadings }) {
  const res = await fetch(`${API_BASE}/api/analyze/clause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      use_headings: useHeadings,
    }),
  });
  return handleJson(res);
}
