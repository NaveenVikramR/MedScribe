"""
Real-system noise set: errors made by real ASR and OCR engines, not by noise models written for this repo.

    python scripts/gate_eval/real_noise.py synthesize   # clean cases -> audio/images -> ASR/OCR text
    python scripts/gate_eval/real_noise.py label        # align system output to the clean script -> labels

Pipeline (docs/RAW_SPAN_GATE_PLAN.md, "Real-system noise"):
  1. 100 new cases from the corpus generator (seed 20261209, ids real_*). Only
     their CLEAN transcripts are used; the generator's own noise is discarded.
  2. Spoken templates (dialogue, dictation): espeak-ng speaks the clean text,
     faster-whisper small.en (beam 5, temperature 0, CPU int8) transcribes it.
     Scanned medication lists: rendered with Pillow, degraded (downscale, blur,
     slight rotation, pixel noise, JPEG; seeded), read by Tesseract 5 (--psm 6).
  3. Labels are derived automatically: each clean term is aligned to the
     system output (character-level difflib, widened to whole words). What the
     engine produced at that position decides the label (see label_term).
     Nobody chose the errors; the labelling rule is mechanical.

System outputs are committed (realnoise_outputs.json) so labelling and scoring
are reproducible without re-running TTS/ASR/OCR, whose results can differ
slightly across CPUs and library versions.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import io
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.lexicon import Lexicon, get_lexicon, load_records, norm  # noqa: E402

DIR = ROOT / "eval_data" / "gate_eval"
OUTPUTS = DIR / "realnoise_outputs.json"
LABELED = DIR / "realnoise.json"
SEED = 20261209
N_CASES = 100
WHISPER = "small.en"

_spec = importlib.util.spec_from_file_location("generate_corpus", ROOT / "scripts/gate_eval/generate_corpus.py")
gc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gc)


# ── 1. clean cases and the clean-side position of every item ─────────────────

def clean_items(case: dict) -> list[dict]:
    """Recover each item's span in the CLEAN transcript. Text between items is
    identical in the clean and noisy transcripts, so walk both in step."""
    noisy, clean = case["noisy_transcript"], case["clean_transcript"]
    items = sorted(case["items"], key=lambda it: it["start"])
    out, pn, pc = [], 0, 0
    for k, it in enumerate(items):
        lit = noisy[pn:it["start"]]
        assert clean[pc:pc + len(lit)] == lit, (case["case_id"], lit)
        pc += len(lit)
        n_end = it["start"] + len(it["raw_span"])
        nxt = items[k + 1]["start"] if k + 1 < len(items) else len(noisy)
        tail = noisy[n_end:nxt]
        # the clean item ends where the following literal text begins
        c_end = clean.find(tail, pc) if tail else (len(clean) if k + 1 == len(items) else pc)
        if tail == "" and k + 1 < len(items):
            raise ValueError(f"adjacent items without a separator in {case['case_id']}")
        out.append(dict(it, clean_text=clean[pc:c_end].strip(), clean_start=pc))
        pc, pn = c_end, n_end
    return out


def build_cases() -> list[dict]:
    gen = gc.Generator(Lexicon(load_records()), SEED)
    cases = []
    for i in range(N_CASES):
        c = gen.case(i, prefix="real")
        cases.append(dict(case_id=c["case_id"], template=c["template"], clean_transcript=c["clean_transcript"],
                          clean_items=[{k: it[k] for k in ("item_id", "label_type", "gold", "accept", "category",
                                                           "clean_text", "clean_start")}
                                       for it in clean_items(c) if it["label_type"] != "dose_unit"]))
    return cases


# ── 2. real systems ───────────────────────────────────────────────────────────

def speak_and_transcribe(text: str, model) -> str:
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "a.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-w", str(wav), text], check=True,
                       capture_output=True)
        import numpy as np
        pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "-"], check=True, capture_output=True).stdout
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segs, _ = model.transcribe(audio, beam_size=5, temperature=0.0, language="en",
                                   condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()


def render_and_ocr(text: str, rng: random.Random) -> str:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    import numpy as np

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    lines = text.rstrip("\n").split("\n")
    img = Image.new("L", (1100, 40 + 34 * len(lines)), 255)
    draw = ImageDraw.Draw(img)
    for k, line in enumerate(lines):
        draw.text((30, 20 + 34 * k), line, font=font, fill=0)
    # a photocopied/faxed page: lose resolution, blur, tilt, speckle, compress
    w, h = img.size
    s = rng.uniform(0.40, 0.55)
    img = img.resize((int(w * s), int(h * s)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.2)))
    img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=255)
    a = np.asarray(img, dtype=np.float32)
    a += np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(12, 22), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(20, 35))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p.jpg"
        p.write_bytes(buf.getvalue())
        r = subprocess.run(["tesseract", str(p), "-", "--psm", "6"], check=True, capture_output=True, text=True)
    return r.stdout.strip()


def synthesize() -> None:
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER, device="cpu", compute_type="int8")
    rng = random.Random(SEED)
    cases = build_cases()
    for c in cases:
        if c["template"] == "scanned_list":
            c["source"], c["system_output"] = "ocr:tesseract-5", render_and_ocr(c["clean_transcript"], rng)
        else:
            c["source"] = f"asr:espeak-ng+faster-whisper-{WHISPER}"
            c["system_output"] = speak_and_transcribe(c["clean_transcript"].replace("\n", ". "), model)
        print(c["case_id"], c["source"], flush=True)
    import faster_whisper
    meta = dict(seed=SEED, n_cases=N_CASES, generator="scripts/gate_eval/real_noise.py synthesize",
                tools=dict(espeak_ng=_version(["espeak-ng", "--version"]), tesseract=_version(["tesseract", "--version"]),
                           faster_whisper=faster_whisper.__version__, whisper_model=WHISPER),
                provenance="fully synthetic text; errors produced by real TTS+ASR / rendering+OCR systems")
    OUTPUTS.write_text(json.dumps(dict(meta, cases=cases), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _version(cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()[0].strip()


# ── 3. labels by alignment ────────────────────────────────────────────────────

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


def align_span(clean: str, out: str, start: int, end: int) -> tuple[int, int] | None:
    """Map clean[start:end] onto `out`; widen to whole words. None if the engine dropped it."""
    sm = difflib.SequenceMatcher(None, clean.lower(), out.lower(), autojunk=False)

    def map_pos(i: int, right: bool) -> int:
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if i1 <= i < i2 or (right and i == i2 and i2 == len(clean)):
                if tag == "equal":
                    return j1 + (i - i1)
                if tag == "delete":
                    return j1
                return j1 + round((i - i1) * (j2 - j1) / max(1, i2 - i1))
        return len(out)

    a, b = map_pos(start, False), map_pos(end - 1, True) + 1
    if b <= a:
        return None
    words = [(m.start(), m.end()) for m in _WORD.finditer(out)]
    hit = [(s, e) for s, e in words if e > a and s < b]
    if not hit:
        return None
    return hit[0][0], hit[-1][1]


def label_term(item: dict, observed: str, lex: Lexicon) -> dict | None:
    """Label one clean term by what the engine wrote in its place."""
    t, accept = item["clean_text"], item["accept"]
    is_abbrev = item["category"] == "abbreviation" and item["label_type"] == "abbreviation"
    in_dict = bool(lex.exact(t))
    same = norm(observed) == norm(t)
    other_valid = (not same) and bool(lex.exact(observed)) and lex.exact_ids(observed) != lex.exact_ids(t)
    base = dict(gold=t, category=item["category"], clean_item_id=item["item_id"])
    if is_abbrev:
        return dict(base, label_type="abbreviation", accept=accept, noise="none" if same else "real_system")
    if same:
        if in_dict:
            return dict(base, label_type="already_correct", accept=accept or [t], noise="none")
        return dict(base, label_type="out_of_dictionary", accept=[], noise="none")
    if other_valid:
        return dict(base, label_type="lookalike_substitution", accept=[], noise="real_system",
                    note=f"engine wrote the valid term {observed!r}")
    if in_dict:
        return dict(base, label_type="correctable", accept=accept or [t], noise="real_system")
    return dict(base, label_type="out_of_dictionary", accept=[], noise="real_system")


def label() -> None:
    doc = json.loads(OUTPUTS.read_text(encoding="utf-8"))
    lex = get_lexicon()
    cases, dropped = [], 0
    for c in doc["cases"]:
        out, items = c["system_output"], []
        for it in c["clean_items"]:
            sp = align_span(c["clean_transcript"], out, it["clean_start"], it["clean_start"] + len(it["clean_text"]))
            if sp is None:
                dropped += 1
                continue
            raw = out[sp[0]:sp[1]]
            lab = label_term(it, raw, lex)
            items.append(dict(item_id=it["item_id"], raw_span=raw, start=sp[0], **lab))
        # two clean terms widened onto the same output words: keep the first only
        items.sort(key=lambda x: x["start"])
        kept, last_end = [], -1
        for x in items:
            if x["start"] >= last_end:
                kept.append(x)
                last_end = x["start"] + len(x["raw_span"])
            else:
                dropped += 1
        cases.append(dict(case_id=c["case_id"], template=c["template"], modality=c["source"].split(":")[0],
                          source=c["source"], noisy_transcript=out, clean_transcript=c["clean_transcript"], items=kept))
    raw = OUTPUTS.read_bytes()
    meta = {k: v for k, v in doc.items() if k != "cases"}
    LABELED.write_text(json.dumps(dict(meta, split="realnoise", outputs_sha256=hashlib.sha256(raw).hexdigest(),
                                       labelling="automatic alignment to the clean script (real_noise.py label)",
                                       items_dropped_by_engine_or_alignment=dropped, cases=cases),
                                  indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    from collections import Counter
    print(Counter(x["label_type"] for c in cases for x in c["items"]), "dropped", dropped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["synthesize", "label"])
    a = ap.parse_args()
    synthesize() if a.step == "synthesize" else label()
