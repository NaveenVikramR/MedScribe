# MedScribe — Medical Transcription Correction & SOAP Note Generation

An offline-capable pipeline that takes a recorded clinical conversation and
turns it into a corrected transcript and a structured SOAP note, with every
correction decision logged and explainable.

```
audio → FasterWhisper (transcription)
      → Groq LLM extraction + pgvector RAG retrieval + confidence-gated correction
      → Groq structuring → ClinicalStructure
      → Groq generation → SOAP note (with a deterministic completeness check)
```

The differentiator over a plain "Whisper + LLM" demo: every correction the
system makes is auditable. Each candidate term gets a logged decision
(corrected / flagged for review / identity-protected / ignored) with the
similarity score and margin that drove it, and the SOAP generator runs a
post-hoc check that every structured fact actually made it into the note text
— see `docs/ARCHITECTURE.md` for the full system diagram and
`docs/TECHNICAL_DEBT.md` for known limitations.

> **Portfolio / research project.** Not a medical device and not for clinical
> use. All data in this repo is synthetic: transcripts are generated from
> templates and the audio is text-to-speech. There is no real patient
> information. Not HIPAA compliant ([`docs/SAFETY.md`](docs/SAFETY.md)).

## Results at a glance

The auto-correction step is guarded by a confidence gate: it edits a term only
if similarity, extractor confidence and the margin over the runner-up all
clear thresholds. Otherwise it holds the term for human review. The gate was
re-evaluated from scratch (audit → new labelled corpus → DEV-only threshold
selection → single sealed TEST run → pre-registered 1000-case confirmation).

Main result, on the Groq + MiniLM production stack (sealed TEST, 120 synthetic
cases, thresholds frozen on DEV before the run):

| Production setting | Auto-corrections | Wrong | 95% upper bound |
|---|---|---|---|
| Confidence gate, DEV-chosen thresholds | 137 | 19 | 20.8% |
| **+ raw-span gate** (checks the transcript text itself; pre-registered) | 102 | 4 | 9.7% |
| Baseline: LLM corrects directly | 304 | 98 | 37.8% |
| Baseline: edit-distance corrector | 46 | 0 | 7.7% |

The raw-span gate removes most wrong edits but still misses the 3% target.
All 4 remaining errors are one span whose "ambiguous" label is under
independent review.

Earlier result, on the offline backend (rule extractor + trigram retriever),
kept for comparison:

| Setting (offline backend, synthetic data) | Auto-corrections | Wrong | 95% upper bound on wrong share |
|---|---|---|---|
| Sealed TEST, 120 cases | 34 | 0 | 10.3% |
| Confirmation set, 1000 cases | 303 | 0 | 1.2% |
| Same 1000 cases, **no gate** | 3985 | 2713 | n/a |

The gate is safe here largely because it is conservative. About three
quarters of garbled drug names are neither fixed nor flagged, and dose/unit
errors are not checked at all. On real ASR errors (Whisper on TTS
audio) it fixes almost nothing: see `docs/RESULTS.md` §11.

Full write-up and limitations: [`docs/RESULTS.md`](docs/RESULTS.md).
Audit of the earlier evaluation: [`docs/AUDIT.md`](docs/AUDIT.md).

## Stack

- **Backend**: Python, FastAPI, FasterWhisper, Groq-hosted LLM (default `openai/gpt-oss-120b`), MiniLM embeddings, PostgreSQL + pgvector
- **Frontend**: React, TypeScript, Vite, Tailwind CSS, React Query

## Project layout

```
backend/        production pipeline (transcription, correction, rag, soap, api)
                + evaluation/coverage/validation tooling used to test and audit it
frontend/       React app — upload audio, inspect results, browse the audit trail
etl/            one-time data pipeline: raw sources -> normalized -> the RAG dictionary
scripts/        corpus generation + benchmark analysis toolchain (reusable, CLI)
eval_data/      benchmark corpus, audit logs, review packages
archive/        historical scripts kept for provenance, not part of the running app
docs/           architecture, deployment, audit, results, safety
```

## Setup

**Backend**

```bash
python -m venv venv
venv\Scripts\activate            # or `source venv/bin/activate` on Linux/Mac
pip install -r requirements.txt
cp .env.example .env             # fill in PG* and GROQ_API_KEY
python -m backend.rag.ingest     # one-time: embed and load the medical dictionary into Postgres
uvicorn backend.api.main:app --reload
```

**Frontend**

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Upload a `.wav`/`.mp3`/`.m4a` file, or visit
`/demo` to browse pre-baked benchmark cases without uploading anything.

## Testing

```bash
pytest backend/
```

The suite also passes with only the lightweight evaluation dependencies
(`pip install -r requirements-eval.txt`; no torch, Groq or Postgres). Each backend subpackage (`correction/`, `rag/`, `soap/`, `coverage/`,
`evaluation/`, `validation/`) has a colocated `test_*.py` suite.

## Evaluation

**Current results: [`docs/RESULTS.md`](docs/RESULTS.md).** The confidence gate
was evaluated on a 240-case synthetic corpus split once into DEV and a sealed
TEST, with thresholds chosen on DEV by a rule fixed in advance and TEST run
exactly once. In short:

* Those numbers are from the **offline backend** (rule extractor + trigram
  retriever). The Groq + MiniLM production stack now has a held-out TEST
  result, with a pre-registered raw-span gate and baselines
  (`docs/RESULTS.md` §10). It makes 102 auto-corrections with 4 wrong; the
  3% target is not met.
* On TEST the chosen thresholds (0.87 / 0.45 / 0.20) made 34 auto-corrections
  with 0 wrong. The legacy thresholds made 29 with 0 wrong.
* A pre-registered 1000-case confirmation set gave 303 auto-corrections with
  0 wrong, so the exact 95% upper bound on wrong auto-corrections is 1.2%
  (offline backend, synthetic data).
* Recall is low: about three quarters of garbled terms that had a dictionary
  target were neither fixed nor flagged.
* Dose/unit errors are not checked at all.
* On real recorded consultations (PriMock57, `docs/RESULTS.md` §17) the
  retuned thresholds made 49 wrong edits out of 63 and the raw-span gate 4
  out of 10, but the raw-span gate fixed only 6 of 174 correctable terms.

The older "68 of 83 items" figure is not comparable to these numbers.
[`docs/AUDIT.md`](docs/AUDIT.md) explains why and lists the weaknesses that
were found.

```bash
pip install -r requirements-eval.txt
python scripts/gate_eval/validate_labels.py
python scripts/gate_eval/sweep.py --backend local
python scripts/gate_eval/ablations.py --backend local
python scripts/gate_eval/check_results_numbers.py
python scripts/rebuild_all.py      # rebuild every table/figure and check it against git
```

The full reproduction steps are in `docs/RESULTS.md` §8, and the corpus is
documented in `eval_data/gate_eval/README.md`. The earlier 25-case stress
benchmark and its fault-tree attribution
(`scripts/analysis/root_cause_analysis.py`) are kept for history; see
`docs/TECHNICAL_DEBT.md`.

## Privacy and local-only mode

`MEDSCRIBE_LOCAL_ONLY=1` disables every Groq call and runs correction on the
offline backend. No note text is written to application logs, and identifiers
are redacted before any text is sent to Groq.
**This is not HIPAA compliant and makes no compliance claim.** See
[`docs/SAFETY.md`](docs/SAFETY.md) for what these controls do and, more
importantly, what they do not cover. Use synthetic data only.

## License and citation

Code and project-authored data are released under the [MIT License](LICENSE).
The third-party term lists in `etl/raw/` keep their original terms (see
`LICENSE`). To cite this work, use [`CITATION.cff`](CITATION.cff); GitHub's
"Cite this repository" button reads it.
