"""
PriMock57 real-speech set (docs/PHONETIC_PRIMOCK_PLAN.md, Part B).

    python scripts/gate_eval/primock.py transcribe --data <primock57 clone> --audio <dir of WAVs>
    python scripts/gate_eval/primock.py label

PriMock57 (Papadopoulos Korfiatis et al., ACL 2022; github.com/babylonhealth/primock57,
CC BY 4.0): 57 role-played primary-care consultations, doctor and patient on
separate channels, with manual utterance-level transcripts. The audio is not
redistributed; `transcribe` reads a local copy (the WAVs are Git LFS objects,
also served at media.githubusercontent.com/media/babylonhealth/primock57/main/audio/).

transcribe: finds every utterance whose manual text contains a dictionary
  term (>= 4 characters, whole word), cuts it from its channel (TextGrid
  boundaries +/- 0.25 s) and runs faster-whisper small.en on it (beam 5,
  temperature 0, CPU int8, no VAD). Writes primock_outputs.json (committed),
  so labelling and scoring never need the audio again.
label: aligns each clean term to the Whisper text with real_noise.align_span,
  labels it with real_noise.label_term, groups utterances into cases and
  writes primock.json.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.gate_eval.lexicon import get_lexicon, norm  # noqa: E402

_spec = importlib.util.spec_from_file_location("real_noise", ROOT / "scripts/gate_eval/real_noise.py")
rn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rn)

DIR = ROOT / "eval_data" / "gate_eval"
OUTPUTS = DIR / "primock_outputs.json"
LABELED = DIR / "primock.json"
WHISPER = "small.en"
PAD = 0.25
MAX_CASE_CHARS = 1200
MIN_TERM_LEN = 4
_IV = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*?)"\s*\n', re.S)


def clean_text(t: str) -> str:
    t = re.sub(r"<UNSURE>(.*?)</UNSURE>", r"\1", t, flags=re.S)
    t = re.sub(r"<[^>]*>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def term_pattern(lex) -> re.Pattern:
    surf = sorted({s.text.lower() for s in lex.surfaces if len(s.text) >= MIN_TERM_LEN}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(s) for s in surf) + r")(?![a-z0-9])")


def find_terms(text: str, pat: re.Pattern) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in pat.finditer(text.lower())]  # finditer: non-overlapping, leftmost, longest alternative first


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(data: str, audio: str) -> None:
    from faster_whisper import WhisperModel
    import faster_whisper
    lex = get_lexicon()
    pat = term_pattern(lex)
    model = WhisperModel(WHISPER, device="cpu", compute_type="int8")
    head = subprocess.check_output(["git", "-C", data, "rev-parse", "HEAD"], text=True).strip()
    utts = []
    done = {}
    if OUTPUTS.exists():
        done = {(u["consultation"], u["speaker"], u["xmin"]): u for u in json.loads(OUTPUTS.read_text())["utterances"]}
    for tg in sorted(glob.glob(f"{data}/transcripts/*.TextGrid")):
        name = Path(tg).stem  # dayN_consultationNN_doctor
        consultation, speaker = name.rsplit("_", 1)
        sig = None
        for a, b, raw in _IV.findall(Path(tg).read_text(encoding="utf-8", errors="replace")):
            ct = clean_text(raw)
            if not ct or not find_terms(ct, pat):
                continue
            key = (consultation, speaker, float(a))
            if key in done:
                utts.append(done[key]); continue
            if sig is None:
                sig = read_wav(f"{audio}/{name}.wav")
            s, e = max(0, int((float(a) - PAD) * 16000)), min(len(sig), int((float(b) + PAD) * 16000))
            segs, _ = model.transcribe(sig[s:e], language="en", beam_size=5, temperature=0.0, vad_filter=False)
            asr = " ".join(x.text.strip() for x in segs).strip()
            utts.append(dict(consultation=consultation, speaker=speaker, xmin=float(a), xmax=float(b),
                             clean=ct, asr=asr))
            if len(utts) % 25 == 0:
                print(len(utts), consultation, speaker, repr(ct[:50]), "->", repr(asr[:50]), flush=True)
                _write(utts, head, faster_whisper.__version__)
    _write(utts, head, faster_whisper.__version__)
    print("utterances", len(utts))


def _write(utts, head, fw_version) -> None:
    OUTPUTS.write_text(json.dumps(dict(
        source="PriMock57 (Papadopoulos Korfiatis et al., ACL 2022), github.com/babylonhealth/primock57, CC BY 4.0",
        source_commit=head, asr=dict(engine="faster-whisper", version=fw_version, model=WHISPER, beam_size=5,
                                     temperature=0.0, compute_type="int8", vad_filter=False, pad_seconds=PAD),
        selection=f"utterances whose manual text contains a dictionary surface of >= {MIN_TERM_LEN} characters",
        utterances=utts), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def accept_for(text: str, lex) -> list[str]:
    """The term as said, plus its salt form (Metformin -> Metformin Hcl); never a brand -> generic rewrite."""
    out = [lex.exact(text)[0].text]
    for s in lex.exact(text):
        if s.kind in ("canonical", "normalized") and norm(s.canonical) not in {norm(x) for x in out}:
            out.append(s.canonical)
    return out


def label() -> None:
    doc = json.loads(OUTPUTS.read_text(encoding="utf-8"))
    lex = get_lexicon()
    pat = term_pattern(lex)
    by_cons: dict[str, list[dict]] = {}
    for u in doc["utterances"]:
        by_cons.setdefault(u["consultation"], []).append(u)
    cases, dropped, n_items = [], 0, 0
    for cons in sorted(by_cons):
        utts = sorted(by_cons[cons], key=lambda u: u["xmin"])
        groups, cur, size = [], [], 0
        for u in utts:
            line = len(u["speaker"]) + 2 + len(u["asr"]) + 1
            if cur and size + line > MAX_CASE_CHARS:
                groups.append(cur); cur, size = [], 0
            cur.append(u); size += line
        if cur:
            groups.append(cur)
        for k, g in enumerate(groups):
            noisy, clean, items = [], [], []
            pos_n = pos_c = 0
            for ui, u in enumerate(g):
                prefix = ("Doctor: " if u["speaker"] == "doctor" else "Patient: ")
                for j, (s, e) in enumerate(find_terms(u["clean"], pat)):
                    n_items += 1
                    t = u["clean"][s:e]
                    sp = rn.align_span(u["clean"], u["asr"], s, e)
                    if sp is None:
                        dropped += 1
                        continue
                    raw = u["asr"][sp[0]:sp[1]]
                    cat = lex.exact(t)[0].category.lower()
                    lab = rn.label_term(dict(clean_text=t, accept=accept_for(t, lex), category=cat,
                                             label_type="", item_id=""), raw, lex)
                    items.append(dict(item_id=f"{cons}_{k}_{ui}_{j}", raw_span=raw,
                                      start=pos_n + len(prefix) + sp[0], speaker=u["speaker"], **lab))
                noisy.append(prefix + u["asr"]); clean.append(prefix + u["clean"])
                pos_n += len(noisy[-1]) + 1
                pos_c += len(clean[-1]) + 1
            items.sort(key=lambda x: x["start"])
            kept, last_end = [], -1
            for x in items:  # two clean terms widened onto the same ASR words: keep the first
                if x["start"] >= last_end:
                    kept.append(x); last_end = x["start"] + len(x["raw_span"])
                else:
                    dropped += 1
            nt = "\n".join(noisy)
            for x in kept:
                assert nt[x["start"]:x["start"] + len(x["raw_span"])] == x["raw_span"], x
            cases.append(dict(case_id=f"primock_{cons}_{k}", template="primock57", modality="asr",
                              noisy_transcript=nt, clean_transcript="\n".join(clean), items=kept))
    meta = {k: v for k, v in doc.items() if k != "utterances"}
    LABELED.write_text(json.dumps(dict(meta, split="primock", outputs_sha256=hashlib.sha256(OUTPUTS.read_bytes()).hexdigest(),
                                       labelling="automatic alignment of manual transcript terms to Whisper output "
                                                 "(primock.py label; real_noise.label_term)",
                                       items_total=n_items, items_dropped_by_engine_or_alignment=dropped, cases=cases),
                                  indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lt = Counter(x["label_type"] for c in cases for x in c["items"])
    med = Counter(x["label_type"] for c in cases for x in c["items"] if x["category"] == "medication")
    print(len(cases), "cases;", dict(lt), "| medications:", dict(med), "| dropped", dropped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["transcribe", "label"])
    ap.add_argument("--data")
    ap.add_argument("--audio")
    a = ap.parse_args()
    transcribe(a.data, a.audio) if a.step == "transcribe" else label()
