"""Segment plain-text contracts into clauses and build data/processed/clauses.csv."""

import csv
import re
from pathlib import Path

from legal_ai.data.loader import load_config, load_cuad_contracts, load_split_map

# Regexes for clause numbers, standalone headings, and page-number artifacts
SECTION_START_RE = re.compile(
    r"^\s*(?:ARTICLE\s+[IVXLCDM\d]+|SECTION\s+\d+(?:\.\d+)*|"
    r"Section\s+\d+(?:\.\d+)*|\d+(?:\.\d+)*\.?|\([a-z0-9]{1,3}\))\b"
)
CLAUSE_NUM_RE = re.compile(
    r"^\s*((?:ARTICLE\s+[IVXLCDM\d]+|SECTION\s+\d+(?:\.\d+)*|"
    r"Section\s+\d+(?:\.\d+)*|\d+(?:\.\d+)*|\([a-z0-9]{1,3}\))\.?)\s+"
)
INLINE_HEADING_RE = re.compile(
    r"^([A-Z][A-Za-z0-9/&, \-]{1,75}?)\s*(?:\.|:|\u2014|--)\s+(.+)$",
    re.DOTALL,
)
PAGE_ARTIFACT_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*of\s*\d+)?|-?\s*\d+\s*-?|[_=\-\*]{3,})\s*$",
    re.IGNORECASE,
)

MAX_BLOCK_CHARS = 2500
CHUNK_TARGET_CHARS = 1500
MIN_CLAUSE_ALNUM = 20
MIN_OVERLAP_CHARS = 10


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_heading_like(line: str) -> bool:
    """Heuristic check for whether a short line looks like a section heading."""
    s = line.strip()
    if not s or len(s) > 120:
        return False
    words = s.split()
    if len(words) > 15:
        return False
    if PAGE_ARTIFACT_RE.match(s):
        return False
    # All caps (at least 3 letters) or starts with a section/article marker
    letters = [ch for ch in s if ch.isalpha()]
    if len(letters) >= 3 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.8:
        return True
    if SECTION_START_RE.match(s) and len(words) <= 10:
        return True
    # Title-case phrase without sentence-ending period in the middle
    cap_words = sum(1 for w in words if w[0].isupper())
    if len(words) <= 10 and cap_words / len(words) >= 0.6 and ". " not in s:
        return True
    return False


def _split_long_block(text: str, base_start: int) -> list[tuple[int, int]]:
    """Split an oversized block on numbered lines first, then sentence boundaries."""
    # Try splitting on lines that begin a new section/clause
    line_starts = [0]
    for m in re.finditer(r"\n", text):
        pos = m.end()
        if SECTION_START_RE.match(text[pos : pos + 40]):
            line_starts.append(pos)

    if len(line_starts) > 1:
        sub_spans = []
        for i, s in enumerate(line_starts):
            e = line_starts[i + 1] if i + 1 < len(line_starts) else len(text)
            piece = text[s:e]
            if len(piece) > MAX_BLOCK_CHARS:
                sub_spans.extend(_split_by_sentences(piece, base_start + s))
            elif piece.strip():
                sub_spans.append((base_start + s, base_start + e))
        return sub_spans

    return _split_by_sentences(text, base_start)


def _split_by_sentences(text: str, base_start: int) -> list[tuple[int, int]]:
    """Group sentences into ~CHUNK_TARGET_CHARS chunks while keeping exact offsets."""
    breaks = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)] + [len(text)]
    chunks = []
    cur_start = breaks[0]
    for idx in range(1, len(breaks)):
        cur_end = breaks[idx]
        if cur_end - cur_start >= CHUNK_TARGET_CHARS or idx == len(breaks) - 1:
            if text[cur_start:cur_end].strip():
                chunks.append((base_start + cur_start, base_start + cur_end))
            cur_start = cur_end
    return chunks


def extract_heading_and_number(raw_text: str) -> tuple[str, str, str]:
    """Return (clause_number, heading, text_no_heading) from a raw clause block."""
    clause_number = ""
    heading = ""
    working = raw_text.strip()

    # Check if the first line is a standalone heading followed by body lines
    lines = [ln.strip() for ln in working.splitlines() if ln.strip()]
    if len(lines) >= 2 and _is_heading_like(lines[0]):
        first_line = lines[0]
        num_m = CLAUSE_NUM_RE.match(first_line)
        if num_m:
            clause_number = num_m.group(1).rstrip(".")
            heading = first_line[num_m.end() :].strip(" .:-")
        else:
            heading = first_line.strip(" .:-")
        body = _clean_ws(" ".join(lines[1:]))
        return clause_number, heading, body if len(body) >= 15 else _clean_ws(working)

    # Otherwise check for a leading clause number and/or inline heading (e.g. "12. Governing Law. ...")
    cleaned = _clean_ws(working)
    remainder = cleaned
    num_m = CLAUSE_NUM_RE.match(remainder)
    if num_m:
        clause_number = num_m.group(1).rstrip(".")
        remainder = remainder[num_m.end() :].strip()

    head_m = INLINE_HEADING_RE.match(remainder)
    if head_m:
        cand_heading = head_m.group(1).strip()
        cand_body = head_m.group(2).strip()
        if _is_heading_like(cand_heading) and len(cand_body) >= 15:
            heading = cand_heading
            return clause_number, heading, cand_body

    return clause_number, heading, cleaned


def segment_contract(text: str) -> list[dict]:
    """Split a plain-text contract into clause dicts with exact character offsets."""
    # Step 1: primary split on blank lines
    raw_spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\n[ \t]*\n+", text):
        if m.start() > pos:
            raw_spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        raw_spans.append((pos, len(text)))

    # Step 2: trim whitespace offsets and split oversized blocks
    refined: list[tuple[int, int]] = []
    for s, e in raw_spans:
        block = text[s:e]
        stripped = block.strip()
        if not stripped or PAGE_ARTIFACT_RE.match(stripped):
            continue
        lead = len(block) - len(block.lstrip())
        trail = len(block) - len(block.rstrip())
        s_trim, e_trim = s + lead, e - trail
        if e_trim - s_trim > MAX_BLOCK_CHARS:
            refined.extend(_split_long_block(text[s_trim:e_trim], s_trim))
        else:
            refined.append((s_trim, e_trim))

    # Step 3: attach standalone heading blocks onto the following clause body
    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(refined):
        s, e = refined[i]
        block = text[s:e].strip()
        if _is_heading_like(block) and i + 1 < len(refined):
            next_s, next_e = refined[i + 1]
            # Merge only if the combined block stays within reasonable clause size
            if next_e - s <= MAX_BLOCK_CHARS + 200:
                merged.append((s, next_e))
                i += 2
                continue
        merged.append((s, e))
        i += 1

    # Step 4: build clause dicts, dropping tiny non-clause artifacts
    clauses = []
    idx = 0
    for s, e in merged:
        raw_block = text[s:e]
        cleaned = _clean_ws(raw_block)
        if sum(ch.isalnum() for ch in cleaned) < MIN_CLAUSE_ALNUM:
            continue
        clause_number, heading, text_no_heading = extract_heading_and_number(raw_block)
        clauses.append(
            {
                "clause_index": idx,
                "clause_number": clause_number,
                "heading": heading,
                "text": cleaned,
                "text_no_heading": text_no_heading,
                "char_start": s,
                "char_end": e,
            }
        )
        idx += 1
    return clauses


def assign_multilabels(
    clause_start: int,
    clause_end: int,
    spans: list[dict],
    categories: list[str],
) -> dict[str, int]:
    """Assign 0/1 per category when an annotated CUAD span overlaps this clause."""
    labels = {c: 0 for c in categories}
    for sp in spans:
        overlap = min(clause_end, sp["end"]) - max(clause_start, sp["start"])
        if overlap <= 0:
            continue
        span_len = max(1, sp["end"] - sp["start"])
        # Require meaningful overlap so 1-char boundary touches do not mislabel neighbors
        if overlap >= MIN_OVERLAP_CHARS or (overlap / span_len) >= 0.5:
            labels[sp["category"]] = 1
    return labels


def build_clauses_csv(config_path: str = "configs/config.yaml") -> Path:
    cfg = load_config(config_path)
    categories: list[str] = cfg["categories"]
    cuad_json = Path(cfg["paths"]["cuad_dir"]) / "CUAD_v1" / "CUAD_v1.json"
    split_map = load_split_map(cfg["paths"]["splits_file"])
    out_path = Path(cfg["paths"]["processed_clauses"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    contracts = load_cuad_contracts(str(cuad_json), categories)
    fieldnames = [
        "clause_id",
        "contract_id",
        "split",
        "clause_index",
        "clause_number",
        "heading",
        "text",
        "text_no_heading",
        "char_start",
        "char_end",
        *categories,
    ]

    total_rows = 0
    split_counts = {"train": 0, "val": 0, "test": 0}
    pos_clause_counts = {s: {c: 0 for c in categories} for s in ("train", "val", "test")}
    multilabel_rows = 0
    zero_label_rows = 0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for contract in contracts:
            cid = contract["contract_id"]
            split = split_map[cid]
            clauses = segment_contract(contract["context"])
            for cl in clauses:
                labels = assign_multilabels(
                    cl["char_start"], cl["char_end"], contract["spans"], categories
                )
                row = {
                    "clause_id": f"{cid}__c{cl['clause_index']:04d}",
                    "contract_id": cid,
                    "split": split,
                    "clause_index": cl["clause_index"],
                    "clause_number": cl["clause_number"],
                    "heading": cl["heading"],
                    "text": cl["text"],
                    "text_no_heading": cl["text_no_heading"],
                    "char_start": cl["char_start"],
                    "char_end": cl["char_end"],
                    **labels,
                }
                writer.writerow(row)
                total_rows += 1
                split_counts[split] += 1
                n_pos = sum(labels.values())
                if n_pos == 0:
                    zero_label_rows += 1
                elif n_pos > 1:
                    multilabel_rows += 1
                for c, val in labels.items():
                    if val:
                        pos_clause_counts[split][c] += 1

    print(f"Wrote {out_path} ({total_rows:,} clauses, {out_path.stat().st_size:,} bytes)")
    print(f"Clauses per split -> train: {split_counts['train']:,}, val: {split_counts['val']:,}, test: {split_counts['test']:,}")
    print(f"All-zero ('no key clause') rows: {zero_label_rows:,} ({100*zero_label_rows/total_rows:.1f}%)")
    print(f"Multi-label rows (>=2 categories): {multilabel_rows:,}")
    print(f"\n{'Category':<36} | {'Train':>6} | {'Val':>5} | {'Test':>5}")
    print("-" * 62)
    for c in categories:
        print(
            f"{c:<36} | {pos_clause_counts['train'][c]:>6} | "
            f"{pos_clause_counts['val'][c]:>5} | {pos_clause_counts['test'][c]:>5}"
        )
    return out_path


def segment_raw_text(text: str, contract_id: str = "UPLOADED_CONTRACT") -> list[dict]:
    """Segment raw pasted/uploaded contract text into clause dicts with clause_id.

    Wrapper around segment_contract() that normalizes line endings and attaches
    stable clause_id values so output plugs directly into extract_contract_facts().
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    clauses = segment_contract(normalized)
    if not clauses and sum(ch.isalnum() for ch in normalized) >= MIN_CLAUSE_ALNUM:
        # Fallback for short single-paragraph pastes that had no blank-line breaks
        cleaned = _clean_ws(normalized)
        cnum, heading, text_no_heading = extract_heading_and_number(normalized)
        clauses = [
            {
                "clause_index": 0,
                "clause_number": cnum,
                "heading": heading,
                "text": cleaned,
                "text_no_heading": text_no_heading,
                "char_start": 0,
                "char_end": len(normalized),
            }
        ]
    for cl in clauses:
        cl["clause_id"] = f"{contract_id}__c{cl['clause_index']:04d}"
    return clauses


if __name__ == "__main__":
    build_clauses_csv()
