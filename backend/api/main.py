"""
Minimal FastAPI wrapper around the existing pipeline functions.

This is the one new backend surface this project needed: there was no HTTP
API at all before this file (every entry point was a CLI script). Every
route below calls the same functions backend/pipeline.py already calls for
the CLI — no new pipeline logic lives here, only request/response plumbing.

Run:
    uvicorn backend.api.main:app --reload
"""

import json
import logging
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from backend.privacy.config import OutboundBlocked, local_only  # noqa: E402
from backend.privacy.safe_logging import configure_logging  # noqa: E402

if local_only():
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models must already be cached locally

from backend.api.schemas import (
    ClinicalStructureOut,
    DemoCaseOut,
    ProcessResult,
    ReviewPackageOut,
    ReviewPackageSummaryOut,
    SoapNoteOut,
)
from backend.correction.service import correct_transcript
from backend.extraction.audit_log import log_audit_entries
from backend.soap.audit_log import log_soap_output
from backend.soap.service import generate_soap_from_transcript
from backend.transcription.engine import load_model, transcribe
from backend.validation.package_builder import build_all_review_packages, build_review_package

REPO_ROOT = Path(__file__).parents[2]
DEMO_CASES_PATH = REPO_ROOT / "eval_data" / "corpus_pipeline_results.json"

configure_logging(logging.INFO)
log = logging.getLogger(__name__)

_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading Whisper model 'base' at startup…")
    model, _ = load_model("base")
    _models["whisper"] = model
    yield
    _models.clear()


app = FastAPI(title="Medical Transcription API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/process", response_model=ProcessResult)
async def process_audio(audio: UploadFile = File(...)) -> ProcessResult:
    if _models.get("whisper") is None:
        raise HTTPException(status_code=503, detail="Whisper model not loaded yet")

    original_stem = Path(audio.filename or "audio").stem
    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await audio.read())
        tmp_path = Path(tmp.name)

    try:
        t0 = time.perf_counter()
        result = transcribe(_models["whisper"], tmp_path)
        transcription_s = time.perf_counter() - t0
        raw_transcript = result.text

        transcript_id = f"{original_stem}_{int(time.time())}"

        t0 = time.perf_counter()
        correction_result = correct_transcript(raw_transcript)
        correction_s = time.perf_counter() - t0

        try:
            log_audit_entries(
                "local" if local_only() else "groq",
                correction_result.audit_log,
                transcript_id=transcript_id,
                transcript_text=raw_transcript,
            )
        except Exception:
            log.warning("Audit logging failed (non-fatal)", exc_info=True)

        t0 = time.perf_counter()
        try:
            note = generate_soap_from_transcript(correction_result.corrected_transcript)
        except OutboundBlocked:
            # Local-only mode: SOAP generation needs the cloud LLM, so it is skipped.
            from backend.soap.models import ClinicalStructure, SOAPNote
            note = SOAPNote(subjective="", objective="", assessment="", plan="",
                            structured_source=ClinicalStructure(),
                            generator_model="unavailable (MEDSCRIBE_LOCAL_ONLY=1)")
        soap_s = time.perf_counter() - t0

        if note.structured_source.model or note.subjective:
            try:
                log_soap_output(transcript_id, note.structured_source, note)
            except Exception:
                log.warning("SOAP audit logging failed (non-fatal)", exc_info=True)

        return ProcessResult(
            transcript_id=transcript_id,
            raw_transcript=raw_transcript,
            corrected_transcript=correction_result.corrected_transcript,
            corrections=[asdict(c) for c in correction_result.corrections],
            review_flags=[asdict(f) for f in correction_result.review_flags],
            audit_log=[asdict(a) for a in correction_result.audit_log],
            structured_output=ClinicalStructureOut(**asdict(note.structured_source)),
            soap_note=SoapNoteOut(
                subjective=note.subjective,
                objective=note.objective,
                assessment=note.assessment,
                plan=note.plan,
                generator_model=note.generator_model,
            ),
            timings={
                "transcription_s": round(transcription_s, 2),
                "correction_s": round(correction_s, 2),
                "soap_s": round(soap_s, 2),
            },
        )
    except Exception as exc:
        # Exception text can echo transcript or model output: log the type only.
        log.error("Pipeline failed (%s).", type(exc).__name__)
        raise HTTPException(status_code=500, detail=f"Pipeline failed ({type(exc).__name__})") from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/review-packages", response_model=list[ReviewPackageSummaryOut])
async def list_review_packages() -> list[ReviewPackageSummaryOut]:
    packages = build_all_review_packages()
    return [
        ReviewPackageSummaryOut(
            case_id=pkg.case_id,
            priority_score=pkg.priority_score,
            priority_flags=pkg.priority_flags,
            audit_summary=asdict(pkg.audit_summary) if pkg.audit_summary else None,
            created_at=pkg.created_at,
        )
        for pkg in packages
    ]


@app.get("/api/review-packages/{case_id}", response_model=ReviewPackageOut)
async def get_review_package(case_id: str) -> ReviewPackageOut:
    pkg = build_review_package(case_id)
    if pkg is None:
        raise HTTPException(status_code=404, detail=f"No review package found for case_id={case_id!r}")
    return ReviewPackageOut(
        case_id=pkg.case_id,
        raw_transcript=pkg.raw_transcript,
        corrected_transcript=pkg.corrected_transcript,
        corrections=[asdict(c) for c in pkg.corrections],
        structured_output=pkg.structured_output,
        soap_note=pkg.soap_note,
        review_required_items=[asdict(r) for r in pkg.review_required_items],
        audit_summary=asdict(pkg.audit_summary) if pkg.audit_summary else None,
        priority_flags=pkg.priority_flags,
        priority_score=pkg.priority_score,
        created_at=pkg.created_at,
        candidate_audit_log=pkg.candidate_audit_log,
    )


@app.get("/api/demo-cases", response_model=list[DemoCaseOut])
async def list_demo_cases() -> list[DemoCaseOut]:
    if not DEMO_CASES_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo corpus file not found")
    raw_cases = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
    return [DemoCaseOut(**case) for case in raw_cases]
