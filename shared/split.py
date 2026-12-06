"""Create a deterministic, contract-level multi-label stratified split (train/val/test)."""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_category_from_question(question: str) -> str:
    match = re.search(r'related to "([^"]+)"', question)
    return match.group(1) if match else question


def load_contract_label_counts(cuad_json_path: Path, categories: list[str]) -> dict[str, dict[str, int]]:
    """Return {contract_title: {category: span_count}} using labels only (no text)."""
    raw = json.loads(cuad_json_path.read_text(encoding="utf-8"))
    cat_set = set(categories)
    contract_spans: dict[str, dict[str, int]] = {}

    for doc in raw["data"]:
        title = doc["title"]
        counts = {c: 0 for c in categories}
        for para in doc["paragraphs"]:
            for qa in para["qas"]:
                cat = extract_category_from_question(qa["question"])
                if cat in cat_set:
                    counts[cat] += len(qa.get("answers", []))
        contract_spans[title] = counts
    return contract_spans


def iterative_stratify_contracts(
    contract_spans: dict[str, dict[str, int]],
    categories: list[str],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[str]]:
    """Greedy multi-label stratification by contract so rare categories appear in every split."""
    rng = random.Random(seed)
    all_contracts = sorted(contract_spans.keys())
    n_total = len(all_contracts)

    # Compute exact contract capacities per split
    n_train = round(ratios["train"] * n_total)
    n_val = round(ratios["val"] * n_total)
    n_test = n_total - n_train - n_val
    remaining_cap = {"train": n_train, "val": n_val, "test": n_test}

    # Binary presence per contract for stratification
    present = {
        title: {c for c in categories if contract_spans[title][c] > 0}
        for title in all_contracts
    }

    # Desired positive contract counts per (category, split)
    desired: dict[str, dict[str, float]] = {}
    for c in categories:
        total_pos = sum(1 for title in all_contracts if c in present[title])
        desired[c] = {
            "train": ratios["train"] * total_pos,
            "val": ratios["val"] * total_pos,
            "test": ratios["test"] * total_pos,
        }

    unassigned = set(all_contracts)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    # Assign contracts with at least one target category, starting from the rarest remaining category
    while True:
        cat_remaining = {
            c: [t for t in unassigned if c in present[t]]
            for c in categories
        }
        non_empty_cats = {c: docs for c, docs in cat_remaining.items() if docs}
        if not non_empty_cats:
            break

        # Pick the category with fewest remaining positive contracts
        rarest_cat = min(
            sorted(non_empty_cats.keys()),
            key=lambda c: len(non_empty_cats[c]),
        )
        candidates = sorted(non_empty_cats[rarest_cat])
        rng.shuffle(candidates)

        for title in candidates:
            if title not in unassigned:
                continue
            valid_splits = [s for s in ("train", "val", "test") if remaining_cap[s] > 0]
            # Prefer split with highest remaining need for rarest_cat, then largest capacity
            best_split = max(
                valid_splits,
                key=lambda s: (
                    round(desired[rarest_cat][s], 6),
                    remaining_cap[s],
                    rng.random(),
                ),
            )
            splits[best_split].append(title)
            unassigned.remove(title)
            remaining_cap[best_split] -= 1
            for c in present[title]:
                desired[c][best_split] -= 1.0

    # Assign remaining contracts (those with none of the 10 categories) randomly to fill capacities
    leftovers = sorted(unassigned)
    rng.shuffle(leftovers)
    for title in leftovers:
        valid_splits = [s for s in ("train", "val", "test") if remaining_cap[s] > 0]
        best_split = max(valid_splits, key=lambda s: (remaining_cap[s], rng.random()))
        splits[best_split].append(title)
        remaining_cap[best_split] -= 1

    for s in splits:
        splits[s].sort()
    return splits


def verify_and_report(
    splits: dict[str, list[str]],
    contract_spans: dict[str, dict[str, int]],
    categories: list[str],
) -> None:
    train_set, val_set, test_set = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert not (train_set & val_set), "Leakage: train and val share contracts!"
    assert not (train_set & test_set), "Leakage: train and test share contracts!"
    assert not (val_set & test_set), "Leakage: val and test share contracts!"
    assert len(train_set | val_set | test_set) == len(contract_spans), "Split does not cover all contracts!"

    print(
        f"Contract split counts -> train: {len(train_set)}, "
        f"val: {len(val_set)}, test: {len(test_set)} (total: {len(contract_spans)})"
    )
    print(
        f"\n{'Category':<36} | {'Train C/S':>11} | {'Val C/S':>9} | {'Test C/S':>9} | Note"
    )
    print("-" * 86)
    warnings = []
    for c in categories:
        row = {}
        for s in ("train", "val", "test"):
            c_pos = sum(1 for t in splits[s] if contract_spans[t][c] > 0)
            s_pos = sum(contract_spans[t][c] for t in splits[s])
            row[s] = (c_pos, s_pos)
            assert c_pos > 0, f"Category {c} has 0 positive contracts in {s}!"
        note = ""
        if row["val"][1] < 15 or row["test"][1] < 15:
            note = "WARN: <15 spans in val/test"
            warnings.append((c, row["val"][1], row["test"][1]))
        print(
            f"{c:<36} | {row['train'][0]:>4}/{row['train'][1]:<6} | "
            f"{row['val'][0]:>3}/{row['val'][1]:<5} | {row['test'][0]:>3}/{row['test'][1]:<5} | {note}"
        )
    if warnings:
        print("\nWARNINGS (<15 positive spans in val or test):")
        for c, v_s, t_s in warnings:
            print(f"  - {c}: val={v_s} spans, test={t_s} spans")
    else:
        print("\nAll categories have >= 15 positive spans in both val and test.")


def main() -> None:
    cfg = load_config()
    cuad_json = Path(cfg["paths"]["cuad_dir"]) / "CUAD_v1" / "CUAD_v1.json"
    categories = cfg["categories"]
    ratios = cfg["split"]
    seed = cfg["seed"]

    contract_spans = load_contract_label_counts(cuad_json, categories)
    splits = iterative_stratify_contracts(contract_spans, categories, ratios, seed)
    verify_and_report(splits, contract_spans, categories)

    payload = {
        "seed": seed,
        "ratios": ratios,
        "categories": categories,
        "splits": splits,
    }
    split_path = Path(cfg["paths"]["splits_file"])
    split_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    split_path.write_bytes(serialized_bytes)

    sha256_hex = hashlib.sha256(serialized_bytes).hexdigest()
    sha_path = Path(cfg["paths"]["splits_sha256"])
    sha_path.write_text(f"{sha256_hex}  {split_path.name}\n", encoding="utf-8")
    print(f"\nSaved {split_path}")
    print(f"SHA256: {sha256_hex} (saved to {sha_path})")


if __name__ == "__main__":
    main()
