"""
FasterWhisper transcription engine.

Usage:
    python -m backend.transcription.engine audio.wav
    python -m backend.transcription.engine audio.wav --model small
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Suppress Windows symlink warning from huggingface_hub cache
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from faster_whisper import WhisperModel

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Suppress noisy httpx download logs from huggingface_hub
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

SUPPORTED_MODELS = ("tiny", "base", "small", "medium", "large-v2", "large-v3")
DEFAULT_MODEL = "base"


@dataclass
class TranscriptionResult:
    text: str
    language: str
    duration_s: float
    model_load_s: float
    transcription_s: float
    segments: list = field(default_factory=list)

    @property
    def realtime_factor(self) -> float:
        """Audio duration / transcription time — higher is faster."""
        return self.duration_s / self.transcription_s if self.transcription_s > 0 else 0.0


def load_model(model_size: str, device: str = "cpu", compute_type: str = "int8") -> WhisperModel:
    log.info("Loading model '%s' on %s (compute_type=%s)…", model_size, device, compute_type)
    t0 = time.perf_counter()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    elapsed = time.perf_counter() - t0
    log.info("Model loaded in %.2fs", elapsed)
    return model, elapsed


def transcribe(
    model: WhisperModel,
    audio_path: Path,
    language: str | None = None,
    beam_size: int = 5,
) -> TranscriptionResult:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    log.info("Transcribing audio (%s).", Path(audio_path).suffix or "no extension")
    t0 = time.perf_counter()

    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=True,
    )

    segments = list(segments_iter)  # consume the generator
    transcription_s = time.perf_counter() - t0

    full_text = " ".join(seg.text.strip() for seg in segments)

    return TranscriptionResult(
        text=full_text,
        language=info.language,
        duration_s=info.duration,
        model_load_s=0.0,  # filled by caller
        transcription_s=transcription_s,
        segments=segments,
    )


def _print_results(result: TranscriptionResult) -> None:
    separator = "-" * 60
    print(separator)
    print(result.text)
    print(separator)
    print(f"Language      : {result.language}")
    print(f"Audio duration: {result.duration_s:.1f}s")
    print(f"Model load    : {result.model_load_s:.2f}s")
    print(f"Transcription : {result.transcription_s:.2f}s")
    print(f"Realtime factor: {result.realtime_factor:.1f}x")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FasterWhisper transcription engine")
    parser.add_argument("audio", type=Path, help="Path to .wav audio file")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=SUPPORTED_MODELS,
        help=f"Whisper model size (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Force language code, e.g. 'en'. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("cpu", "cuda"),
        help="Inference device (default: cpu)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        choices=("int8", "float16", "float32"),
        dest="compute_type",
        help="Quantization level (default: int8)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        dest="beam_size",
        help="Beam search width (default: 5)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        model, load_time = load_model(args.model, args.device, args.compute_type)
        result = transcribe(model, args.audio, language=args.language, beam_size=args.beam_size)
        result.model_load_s = load_time
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        log.error("Transcription failed: %s", exc)
        return 1

    _print_results(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
