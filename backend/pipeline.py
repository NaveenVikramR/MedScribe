"""
End-to-end medical transcription pipeline.

Stages:
  1. Transcription  — FasterWhisper (offline, CPU)
  2. Correction     — Gemini term extraction + pgvector RAG + engine

Run:
    python -m backend.pipeline audio.wav
    python -m backend.pipeline audio.wav --model small
    python -m backend.pipeline audio.wav --skip-correction
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from backend.privacy.config import local_only  # noqa: E402
from backend.privacy.safe_logging import configure_logging  # noqa: E402

if local_only():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # models must already be cached locally

configure_logging(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

SEP = "=" * 72
LINE = "-" * 72


def _header(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def _step(n: int, title: str) -> None:
    print(f"\n[STEP {n}] {title}")


def _run_transcription(audio_path: Path, model_size: str) -> tuple[str, float]:
    from backend.transcription.engine import load_model, transcribe

    model, load_time = load_model(model_size)
    result = transcribe(model, audio_path)
    result.model_load_s = load_time

    print(f"  Audio file  : {audio_path}")
    print(f"  Model       : {model_size}")
    print(f"  Language    : {result.language}")
    print(f"  Duration    : {result.duration_s:.1f}s")
    print(f"  Model load  : {result.model_load_s:.2f}s")
    print(f"  Transcribe  : {result.transcription_s:.2f}s  "
          f"(realtime {result.realtime_factor:.1f}x)")
    print(f"\n  Raw Transcript:")
    print(f"  {LINE}")
    for line in result.text.split(". "):
        if line.strip():
            print(f"  {line.strip()}.")
    print(f"  {LINE}")

    total = result.model_load_s + result.transcription_s
    return result.text, total


def _run_correction(raw_transcript: str, transcript_id: str | None = None) -> tuple[str, float]:
    from backend.correction.models import CorrectionConfig
    from backend.correction.service import correct_transcript
    from backend.extraction.audit_log import log_audit_entries

    t0 = time.perf_counter()
    config = CorrectionConfig(
        auto_correct_threshold=0.90,
        review_threshold=0.80,
        top_k=3,
    )
    result = correct_transcript(raw_transcript, config)
    elapsed = time.perf_counter() - t0

    try:
        log_audit_entries(
            "local" if local_only() else "groq",
            result.audit_log,
            transcript_id=transcript_id,
            transcript_text=raw_transcript,
        )
    except Exception as exc:
        log.warning("Audit logging failed (non-fatal): %s", type(exc).__name__)

    print(f"  Candidates extracted : {result.candidates_extracted}")
    print(f"  Auto-corrections     : {len(result.corrections)}")
    print(f"  Flagged for review   : {len(result.review_flags)}")
    print(f"  Ignored              : "
          f"{sum(1 for a in result.audit_log if a.action == 'ignored')}")

    if result.corrections:
        print(f"\n  Corrections Applied:")
        for c in result.corrections:
            print(
                f"    {c.original_term!r:20} ->  {c.corrected_term!r:20} "
                f"[{c.category}, sim={c.similarity:.3f}]"
            )

    if result.review_flags:
        print(f"\n  Flagged for Human Review:")
        for f in result.review_flags:
            print(
                f"    {f.original_term!r:20} ->? {f.suggested_term!r:20} "
                f"[{f.category}, sim={f.similarity:.3f}]"
            )

    print(f"\n  Corrected Transcript:")
    print(f"  {LINE}")
    for line in result.corrected_transcript.split(". "):
        if line.strip():
            print(f"  {line.strip()}.")
    print(f"  {LINE}")

    return result.corrected_transcript, elapsed


def _run_soap(corrected_transcript: str, transcript_id: str) -> float:
    from backend.soap.audit_log import log_soap_output
    from backend.soap.service import generate_soap_from_transcript

    t0 = time.perf_counter()
    note = generate_soap_from_transcript(corrected_transcript)
    elapsed = time.perf_counter() - t0

    try:
        log_soap_output(transcript_id, note.structured_source, note)
    except Exception as exc:
        log.warning("SOAP audit logging failed (non-fatal): %s", type(exc).__name__)

    print(f"  Medications  : {len(note.structured_source.medications)}")
    print(f"  Conditions   : {len(note.structured_source.conditions)}")
    print(f"  Procedures   : {len(note.structured_source.procedures)}")
    print(f"  Allergies    : {len(note.structured_source.allergies)}")

    print(f"\n  SOAP Note:")
    print(f"  {LINE}")
    print(f"  S: {note.subjective}")
    print(f"  O: {note.objective}")
    print(f"  A: {note.assessment}")
    print(f"  P: {note.plan}")
    print(f"  {LINE}")

    return elapsed


def run_pipeline(audio_path: Path, model_size: str, skip_correction: bool, skip_soap: bool = False) -> int:
    t_pipeline = time.perf_counter()

    _header("MEDICAL TRANSCRIPTION PIPELINE")

    # ── Step 1: Transcription ─────────────────────────────────────────────────
    _step(1, "Transcription  (FasterWhisper)")
    try:
        raw_transcript, t_transcription = _run_transcription(audio_path, model_size)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    except Exception as exc:
        log.error("Transcription failed: %s", type(exc).__name__)
        return 1

    if skip_correction:
        _header(f"DONE  (correction skipped)  |  {t_transcription:.1f}s")
        return 0

    # ── Step 2: Medical Term Correction ───────────────────────────────────────
    _step(2, "Medical Term Correction  (Gemini + pgvector RAG)")
    transcript_id = f"{audio_path.stem}_{int(time.time())}"
    corrected_transcript = raw_transcript
    try:
        corrected_transcript, t_correction = _run_correction(raw_transcript, transcript_id=transcript_id)
    except Exception as exc:
        log.warning("Correction step failed (%s) — showing raw transcript.", type(exc).__name__)
        print(f"\n  Raw Transcript (uncorrected):")
        print(f"  {LINE}")
        print(f"  {raw_transcript}")
        print(f"  {LINE}")
        t_correction = 0.0

    t_soap = 0.0
    if local_only() and not skip_soap:
        print("\n  SOAP generation skipped: it needs the cloud LLM and MEDSCRIBE_LOCAL_ONLY=1 is set.")
        skip_soap = True
    if not skip_soap:
        _step(3, "SOAP Note Generation  (structuring + generation)")
        try:
            t_soap = _run_soap(corrected_transcript, transcript_id)
        except Exception as exc:
            log.warning("SOAP generation failed (non-fatal): %s", type(exc).__name__)

    total = time.perf_counter() - t_pipeline
    _header(
        f"PIPELINE COMPLETE  |  "
        f"transcription={t_transcription:.1f}s  "
        f"correction={t_correction:.1f}s  "
        f"soap={t_soap:.1f}s  "
        f"total={total:.1f}s"
    )
    print()
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Medical transcription pipeline: audio -> corrected transcript"
    )
    parser.add_argument("audio", type=Path, help="Path to audio file (.wav / .mp3)")
    parser.add_argument(
        "--model",
        default="base",
        choices=("tiny", "base", "small", "medium", "large-v2", "large-v3"),
        help="Whisper model size (default: base)",
    )
    parser.add_argument(
        "--skip-correction",
        action="store_true",
        dest="skip_correction",
        help="Skip Gemini + RAG correction, output raw transcript only",
    )
    parser.add_argument(
        "--skip-soap",
        action="store_true",
        dest="skip_soap",
        help="Skip SOAP note generation",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(run_pipeline(args.audio, args.model, args.skip_correction, args.skip_soap))
