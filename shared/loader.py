"""Load project config, contract splits, CUAD annotations, and processed clauses CSV."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd
import yaml


@dataclass
class Clause:
    """Single segmented clause from a contract with optional multi-label ground truth."""

    clause_id: str
    contract_id: str
    split: str
    clause_index: int
    clause_number: str
    heading: str
    text: str
    text_no_heading: str
    char_start: int
    char_end: int
    labels: dict[str, int] = field(default_factory=dict)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split_map(split_path: str = "data/splits/split.json") -> dict[str, str]:
    """Return {contract_id: split_name} from the locked contract split file."""
    data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for split_name, contract_ids in data["splits"].items():
        for cid in contract_ids:
            mapping[cid] = split_name
    return mapping


def _extract_category_from_question(question: str) -> str:
    match = re.search(r'related to "([^"]+)"', question)
    return match.group(1) if match else question


def load_cuad_contracts(cuad_json_path: str, categories: list[str]) -> list[dict]:
    """Load CUAD contracts with full text and character-offset spans for target categories."""
    raw = json.loads(Path(cuad_json_path).read_text(encoding="utf-8"))
    cat_set = set(categories)
    contracts = []

    for doc in raw["data"]:
        title = doc["title"]
        # CUAD SQuAD JSON has one full-contract paragraph per document
        para = doc["paragraphs"][0]
        context = para["context"]
        spans = []
        for qa in para["qas"]:
            cat = _extract_category_from_question(qa["question"])
            if cat not in cat_set:
                continue
            for ans in qa.get("answers", []):
                ans_text = ans.get("text", "")
                if not ans_text.strip():
                    continue
                start = int(ans["answer_start"])
                end = start + len(ans_text)
                spans.append({"category": cat, "start": start, "end": end})
        contracts.append({"contract_id": title, "context": context, "spans": spans})
    return contracts


def load_clauses_csv(
    csv_path: str = "data/processed/clauses.csv",
    splits: list[str] | None = None,
) -> pd.DataFrame:
    """Load processed clauses CSV, optionally restricted to specific splits (e.g. ['train', 'val'])."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    if splits is not None:
        df = df[df["split"].isin(splits)].reset_index(drop=True)
    return df
