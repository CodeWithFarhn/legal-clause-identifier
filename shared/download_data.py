"""Download CUAD v1 (Zenodo) and LEDGAR (Hugging Face coastalcph/lex_glue) into data/raw/."""

import json
import zipfile
from pathlib import Path
import requests

CUAD_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
LEDGAR_PARQUET_API = "https://huggingface.co/api/datasets/coastalcph/lex_glue/parquet/ledgar"
LEDGAR_INFO_API = "https://datasets-server.huggingface.co/info?dataset=coastalcph/lex_glue&config=ledgar"

RAW_DIR = Path("data/raw")
CUAD_DIR = RAW_DIR / "cuad"
LEDGAR_DIR = RAW_DIR / "ledgar"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already exists: {dest} ({dest.stat().st_size:,} bytes)")
        return
    print(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Saved {dest} ({dest.stat().st_size:,} bytes)")


def download_cuad() -> None:
    zip_path = CUAD_DIR / "CUAD_v1.zip"
    download_file(CUAD_URL, zip_path)
    extract_marker = CUAD_DIR / "CUAD_v1" / "CUAD_v1.json"
    if not extract_marker.exists():
        print(f"Extracting {zip_path} -> {CUAD_DIR}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Skip full_contract_pdf to save disk space; we only need plain text and JSON/CSV annotations
            members = [m for m in zf.namelist() if "full_contract_pdf/" not in m]
            zf.extractall(CUAD_DIR, members=members)
        print(f"Extracted {len(members)} files from CUAD_v1.zip (skipped PDFs)")
    else:
        print(f"Already extracted: {extract_marker}")


def download_ledgar() -> None:
    LEDGAR_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching LEDGAR parquet URLs from {LEDGAR_PARQUET_API}")
    resp = requests.get(LEDGAR_PARQUET_API, timeout=30)
    resp.raise_for_status()
    splits = resp.json()
    for split_name, urls in splits.items():
        for idx, url in enumerate(urls):
            suffix = f"_{idx}" if len(urls) > 1 else ""
            dest = LEDGAR_DIR / f"ledgar_{split_name}{suffix}.parquet"
            download_file(url, dest)

    print(f"Fetching LEDGAR metadata from {LEDGAR_INFO_API}")
    info_resp = requests.get(LEDGAR_INFO_API, timeout=30)
    info_resp.raise_for_status()
    info_data = info_resp.json()
    meta_path = LEDGAR_DIR / "ledgar_info.json"
    meta_path.write_text(json.dumps(info_data, indent=2), encoding="utf-8")
    print(f"Saved {meta_path}")


if __name__ == "__main__":
    download_cuad()
    download_ledgar()
    print("Done.")
