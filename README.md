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

## Stack

- **Backend**: Python, FastAPI, FasterWhisper, Groq (Llama 3.3 70B), PostgreSQL + pgvector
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
docs/           architecture, deployment, frontend design docs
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

Each backend subpackage (`correction/`, `rag/`, `soap/`, `coverage/`,
`evaluation/`, `validation/`) has a colocated `test_*.py` suite.

## Evaluation

The pipeline was stress-tested against a 25-case synthetic benchmark
spanning ASR corruption, sound-alike drug pairs, and dictionary coverage
gaps. `scripts/analysis/root_cause_analysis.py` reproduces the fault-tree
attribution (which pipeline stage — extraction, normalization, retrieval, or
threshold gating — caused each failure) from the logged audit data, no new
API calls required. See `docs/TECHNICAL_DEBT.md` for the defects this found
and fixed.
