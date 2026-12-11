"""Cross-check Python forward-chaining rule outputs against SWI-Prolog (legal_ai/reasoning/rules.pl)."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from legal_ai.reasoning.engine import build_working_memory, run_forward_chaining

RULES_PL = Path(__file__).with_name("rules.pl").resolve()


def find_swipl() -> str | None:
    """Locate swipl executable on PATH or standard Windows install location."""
    found = shutil.which("swipl")
    if found:
        return found
    win_default = Path(r"C:\Program Files\swipl\bin\swipl.exe")
    if win_default.exists():
        return str(win_default)
    return None


def _prolog_escape(atom: str) -> str:
    return atom.replace("\\", "\\\\").replace("'", "\\'")


def query_prolog_batch(kbs: list[dict], swipl_bin: str) -> dict[str, set[str]]:
    """Run SWI-Prolog once over a batch of contract KBs for fast, exact verification."""
    lines = [f":- consult('{_prolog_escape(RULES_PL.as_posix())}').", ":- dynamic contract_check/1."]
    lines.append("")
    lines.append("run_all :-")

    for idx, kb in enumerate(kbs):
        wm = build_working_memory(kb)
        cid_esc = _prolog_escape(kb["contract_id"])
        lines.append("    retractall(has_clause(_)),")
        lines.append("    retractall(has_fact(_)),")
        for atom in sorted(wm):
            if atom.startswith("has_clause:"):
                cat = _prolog_escape(atom.split(":", 1)[1])
                lines.append(f"    assertz(has_clause('{cat}')),")
            elif atom.startswith("has_fact:"):
                fname = _prolog_escape(atom.split(":", 1)[1])
                lines.append(f"    assertz(has_fact({fname})),")
        lines.append(
            f"    findall(R, fired_rule(R, _), Rs_{idx}), "
            f"sort(Rs_{idx}, SRs_{idx}), "
            f"format('CONTRACT~t~w|~w~n', ['{cid_esc}', SRs_{idx}]),"
        )

    lines.append("    true.")

    with tempfile.NamedTemporaryFile("w", suffix=".pl", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(lines) + "\n")
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [swipl_bin, "-q", "-s", str(tmp_path), "-g", "run_all", "-t", "halt"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    prolog_out: dict[str, set[str]] = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("CONTRACT"):
            continue
        rest = line[len("CONTRACT") :].strip()
        cid, raw_list = rest.split("|", 1)
        inner = raw_list.strip().strip("[]")
        rules = {r.strip().strip("'") for r in inner.split(",") if r.strip()}
        prolog_out[cid] = rules
    return prolog_out


def compare_python_vs_prolog(kbs: list[dict]) -> dict:
    """Compare Python forward-chaining engine vs SWI-Prolog across all given contract KBs."""
    swipl_bin = find_swipl()
    if not swipl_bin:
        return {"swipl_available": False, "agreement_pct": None, "mismatches": []}

    prolog_map = query_prolog_batch(kbs, swipl_bin)
    agreed = 0
    mismatches = []
    for kb in kbs:
        cid = kb["contract_id"]
        _, traces = run_forward_chaining(kb)
        py_rules = {t.rule.rule_id for t in traces}
        pl_rules = prolog_map.get(cid, set())
        if py_rules == pl_rules:
            agreed += 1
        else:
            mismatches.append({"contract_id": cid, "python": sorted(py_rules), "prolog": sorted(pl_rules)})

    total = len(kbs)
    pct = (100.0 * agreed / total) if total else 100.0
    return {
        "swipl_available": True,
        "swipl_path": swipl_bin,
        "contracts_checked": total,
        "agreed": agreed,
        "agreement_pct": round(pct, 2),
        "mismatches": mismatches,
    }
