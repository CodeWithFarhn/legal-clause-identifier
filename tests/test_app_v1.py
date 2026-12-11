"""Integration and security tests for the v1 Legal Document Reasoning Demo App."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from legal_ai.service import MAX_CLAUSE_CHARS, MAX_CONTRACT_CHARS, LegalReasoningService, ModelIntegrityError
from app.api.main import MAX_UPLOAD_BYTES, create_app
from legal_ai.data.segmenter import segment_raw_text


@pytest.fixture(scope="module")
def client():
    app = create_app("models/frozen")
    with TestClient(app) as c:
        yield c


def test_segment_raw_text_crlf_and_single_paragraph():
    clauses = segment_raw_text("1. Governing Law.\r\nThis Agreement is governed by Delaware law.")
    assert len(clauses) == 1
    assert clauses[0]["clause_id"] == "UPLOADED_CONTRACT__c0000"
    assert "Delaware" in clauses[0]["text"]


def test_model_hash_verification_blocks_tampered_pickle(tmp_path: Path):
    """Ensure LegalReasoningService refuses to unpickle if a model SHA-256 does not match manifest.json."""
    frozen_src = Path("models/frozen")
    frozen_copy = tmp_path / "frozen"
    shutil.copytree(frozen_src, frozen_copy)

    # Tamper with one byte of mlp_no_headings.pkl
    target_pkl = frozen_copy / "mlp_no_headings.pkl"
    raw = bytearray(target_pkl.read_bytes())
    raw[0] ^= 0xFF
    target_pkl.write_bytes(bytes(raw))

    with pytest.raises(ModelIntegrityError, match="SHA-256 verification failed"):
        LegalReasoningService(frozen_dir=frozen_copy)


def test_health_and_samples(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_verified"] is True
    assert len(body["categories"]) == 10
    assert "not legal advice" in body["disclaimer"].lower()
    assert "segment differently" in body["segmentation_note"].lower()

    s_res = client.get("/api/samples")
    assert s_res.status_code == 200
    assert len(s_res.json()["samples"]) >= 2


def test_single_clause_playground_and_dt_path(client: TestClient):
    res = client.post(
        "/api/analyze/clause",
        json={
            "text": "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware.",
            "use_headings": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["predictions"]) == 10
    assert "Governing Law" in data["mlp_predicted_categories"]
    gov_row = next(r for r in data["predictions"] if r["category"] == "Governing Law")
    assert 0.0 <= gov_row["mlp_prob"] <= 1.0
    assert 0.0 <= gov_row["mlp_threshold"] <= 1.0
    assert len(gov_row["dt_path"]["steps"]) >= 1
    assert gov_row["dt_path"]["rule_text"].startswith("IF ")


def test_contract_analyzer_rules_and_prolog(client: TestClient):
    samples = client.get("/api/samples").json()["samples"]
    saas_text = samples[0]["text"]
    res = client.post(
        "/api/analyze/contract",
        json={
            "text": saas_text,
            "model": "mlp",
            "use_headings": False,
            "check_prolog": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["summary"]["total_clauses"] >= 5
    assert data["summary"]["total_flags"] >= 1
    assert all(f["is_complete"] for f in data["flags"])
    assert "Delaware" in data["facts"]["governing_laws"]
    if data["prolog_check"]["swipl_available"]:
        assert data["prolog_check"]["agreement_pct"] == 100.0


def test_input_size_and_validation_caps(client: TestClient):
    # Empty clause / contract rejected
    assert client.post("/api/analyze/clause", json={"text": ""}).status_code == 422
    assert client.post("/api/analyze/contract", json={"text": ""}).status_code == 422

    # Oversized clause / contract rejected
    assert client.post("/api/analyze/clause", json={"text": "a" * (MAX_CLAUSE_CHARS + 1)}).status_code == 422
    assert client.post("/api/analyze/contract", json={"text": "a" * (MAX_CONTRACT_CHARS + 1)}).status_code == 422

    # Invalid model enum rejected
    assert client.post("/api/analyze/contract", json={"text": "Some valid clause text here.", "model": "llm"}).status_code == 422


def test_upload_safety_controls(client: TestClient):
    # Non-.txt rejected
    res_pdf = client.post(
        "/api/analyze/upload",
        files={"file": ("contract.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert res_pdf.status_code == 400

    # Binary disguised as .txt rejected
    res_bin = client.post(
        "/api/analyze/upload",
        files={"file": ("evil.txt", b"hello\x00world", "text/plain")},
    )
    assert res_bin.status_code == 400

    # Oversized .txt rejected with 413
    res_big = client.post(
        "/api/analyze/upload",
        files={"file": ("big.txt", b"a" * (MAX_UPLOAD_BYTES + 10), "text/plain")},
    )
    assert res_big.status_code == 413

    # Valid .txt accepted
    valid_txt = b"1. Governing Law.\nThis Agreement shall be governed by the laws of New York."
    res_ok = client.post(
        "/api/analyze/upload",
        files={"file": ("agreement.txt", valid_txt, "text/plain")},
        data={"model": "mlp", "use_headings": "false", "check_prolog": "false"},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["summary"]["total_clauses"] == 1
