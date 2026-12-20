"""FastAPI application serving the Legal Document Reasoning API and built frontend.

Security & privacy properties:
- Frozen model SHA-256 hashes are verified against manifest.json before unpickling.
- Input text and uploaded .txt files are size-capped and processed strictly in memory.
- Uploaded contract text is never written to disk or logged.
"""

from contextlib import asynccontextmanager
import csv
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from legal_ai.reasoning.explain import DISCLAIMER
from legal_ai.service import (
    MAX_CONTRACT_CHARS,
    SAMPLE_CONTRACTS,
    SEGMENTATION_NOTE,
    LegalReasoningService,
    ModelIntegrityError,
)
from app.api.schemas import ClauseRequest, ContractRequest

MAX_UPLOAD_BYTES = MAX_CONTRACT_CHARS  # 250 KB UTF-8 plain text cap
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _load_evaluation_reports(reports_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Read locked evaluation JSON and experiment log CSV once (read-only)."""
    test_eval_path = reports_dir / "test_evaluation.json"
    experiments_path = reports_dir / "experiments.csv"

    if not test_eval_path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {test_eval_path}")

    with test_eval_path.open("r", encoding="utf-8") as fh:
        test_evaluation = json.load(fh)

    experiments: list[dict[str, Any]] = []
    if experiments_path.exists():
        with experiments_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                parsed = dict(row)
                for num_key in (
                    "val_macro_p",
                    "val_macro_r",
                    "val_macro_f1",
                    "val_contract_macro_p",
                    "val_contract_macro_r",
                    "val_contract_macro_f1",
                ):
                    val = parsed.get(num_key)
                    if val not in (None, ""):
                        try:
                            parsed[num_key] = float(val)
                        except ValueError:
                            pass
                experiments.append(parsed)

    return {
        "test_evaluation": test_evaluation,
        "experiments": experiments,
        "disclaimer": DISCLAIMER,
    }


def create_app(
    frozen_dir: str | Path = "models/frozen",
    reports_dir: str | Path = REPORTS_DIR,
) -> FastAPI:
    state: dict[str, Any] = {"service": None, "evaluation": None}
    resolved_reports = Path(reports_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["service"] = LegalReasoningService(frozen_dir=frozen_dir)
        try:
            state["evaluation"] = _load_evaluation_reports(resolved_reports)
        except FileNotFoundError:
            state["evaluation"] = None
        yield
        state["service"] = None
        state["evaluation"] = None

    app = FastAPI(
        title="Explainable Legal Document Reasoning API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def _get_service() -> LegalReasoningService:
        svc = state.get("service")
        if svc is None:
            raise HTTPException(status_code=503, detail="Inference service is not initialized.")
        return svc

    @app.exception_handler(ModelIntegrityError)
    async def _integrity_handler(_request, exc: ModelIntegrityError):
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.get("/api/health")
    def health():
        svc = _get_service()
        return {
            "status": "ok",
            "models_verified": all(v["matched"] for v in svc.hash_report.values()),
            "verified_files": len(svc.hash_report),
            "swipl_available": svc.swipl_available,
            "categories": svc.categories,
            "limits": {
                "max_contract_chars": MAX_CONTRACT_CHARS,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
            },
            "disclaimer": DISCLAIMER,
            "segmentation_note": SEGMENTATION_NOTE,
        }

    @app.get("/api/samples")
    def samples():
        return {"samples": SAMPLE_CONTRACTS}

    @app.get("/api/evaluation")
    def evaluation():
        cached = state.get("evaluation")
        if cached is None:
            try:
                cached = _load_evaluation_reports(resolved_reports)
                state["evaluation"] = cached
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from None
        return cached

    @app.post("/api/analyze/clause")
    def analyze_clause(req: ClauseRequest):
        svc = _get_service()
        try:
            return svc.analyze_clause(req.text, use_headings=req.use_headings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/analyze/contract")
    def analyze_contract(req: ContractRequest):
        svc = _get_service()
        try:
            return svc.analyze_contract(
                req.text,
                model=req.model,
                use_headings=req.use_headings,
                check_prolog=req.check_prolog,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post("/api/analyze/upload")
    async def analyze_upload(
        file: UploadFile = File(...),
        model: Literal["mlp", "decision_tree", "baseline"] = Form("mlp"),
        use_headings: bool = Form(False),
        check_prolog: bool = Form(False),
    ):
        svc = _get_service()
        filename = (file.filename or "").lower()
        if not filename.endswith(".txt"):
            raise HTTPException(status_code=400, detail="Only plain-text .txt files are supported in v1.")

        # Read strictly capped bytes into memory (never stored on disk or logged)
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum size of {MAX_UPLOAD_BYTES // 1000} KB.",
            )
        if b"\x00" in raw:
            raise HTTPException(status_code=400, detail="Binary content detected; upload UTF-8 plain text.")

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File must be valid UTF-8 plain text.") from None

        try:
            return svc.analyze_contract(
                text,
                model=model,
                use_headings=use_headings,
                check_prolog=check_prolog,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    # Serve built React frontend at "/" when frontend/dist is present
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000, reload=False, access_log=False)
