# MedScribe — frontend

React + TypeScript + Vite + Tailwind frontend for the medical transcription
correction and SOAP note generation pipeline. Upload audio, watch it run
through Whisper → medical-term correction (RAG over a 7,000-term dictionary)
→ SOAP note generation, then inspect *why* the pipeline made each decision —
not just the final note.

Full architecture, API design rationale, and the backend inspection this was
built from: [`../FRONTEND_ARCHITECTURE.md`](../FRONTEND_ARCHITECTURE.md).

## Why this exists

Most ASR-to-clinical-note demos are a black box: audio in, text out. This one
exposes the pipeline's own audit trail — every correction decision
(similarity score, top1/top2 margin, why something was auto-corrected vs.
flagged vs. left alone), and which pipeline stage lost or recovered which
fact. The Audit view isn't a separate debugging tool bolted on after the
fact; it's a read-through of data the backend was already logging for its
own evaluation suite.

## Stack

- React 19 + TypeScript + Vite
- Tailwind CSS v4 (via `@tailwindcss/vite`, no separate config file)
- React Router v6 (4 routes, no nested auth/role guards — there's no auth)
- TanStack React Query for all network state
- One React Context (`ActiveCaseContext`) for the one piece of state that's
  genuinely shared across sibling tabs — no Redux

## Running it

Backend (from the repo root, with the Python venv active):

```
uvicorn backend.api.main:app --reload
```

Frontend:

```
cd frontend
npm install
npm run dev
```

Vite's dev server proxies `/api/*` to `http://127.0.0.1:8000` (see
`vite.config.ts`), so the frontend and backend can run on separate ports
without a CORS dance in development.

## Pages

| Route | What it shows |
|---|---|
| `/` | Upload audio (.wav/.mp3/.m4a) and run it through the full pipeline |
| `/results/:caseId` | Raw vs. corrected transcript (with inline correction highlights), the corrections table, and the generated SOAP note |
| `/results/:caseId/audit` | Every candidate the correction engine considered — including ones that were silently ignored or identity-protected, not just the ones that became a visible correction — with a plain-language explanation of why each decision was made |
| `/demo` | Browse the 25-case synthetic benchmark corpus without uploading anything |

## What's real vs. what's a known simplification

- The pipeline runs synchronously inside one HTTP request (transcription →
  correction → SOAP generation, 10–30s for a few-minute clip). There's no
  job queue or websocket progress stream — the upload screen shows all three
  stages as "in progress" together rather than faking granular progress
  events that don't exist.
- The Audit page's fault-tree explanations are a **client-side heuristic**
  computed from fields the API already returns (action/similarity/margin) —
  not the same `_diagnose_failure` fault tree the backend's eval suite uses,
  which requires labeled ground truth that doesn't exist for live production
  audio.
- The Demo page and Results page intentionally use different components —
  a freshly-processed case (`ProcessResult`) and a pre-baked corpus case
  (`DemoCase`) are genuinely different shapes (the corpus snapshot has no
  per-correction similarity scores or timings), so unifying them into one
  view would mean inventing data.
