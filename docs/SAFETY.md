# PHI handling: what this does and what it does not do

**This project is not HIPAA compliant and makes no compliance claim.** Nothing
here has been reviewed by a privacy officer, a lawyer or a security auditor.
These are engineering controls that reduce how much patient text is exposed.
They do not make it safe to run on real patient data. Use synthetic data only
unless your organisation has done its own review.

## What is in place

| Control | Where | How to check |
|---|---|---|
| **No note text in application logs.** Log calls in the correction, retrieval, extraction, SOAP, API and CLI code log counts, lengths, dictionary ids and exception *types*, never transcript text, extracted spans, retrieval queries or model output. | `backend/correction/*`, `backend/rag/retrieve.py`, `backend/soap/*`, `backend/api/main.py`, `backend/pipeline.py` | `backend/privacy/test_no_phi_in_logs.py`: runs the pipeline paths on a canary transcript and fails if any canary string reaches a log record. A static AST check fails if any `log.*` call in `backend/` is passed a transcript-derived variable or an f-string built from one. |
| **Redaction before any text leaves the process.** Every Groq call (term extraction, SOAP structuring, SOAP generation) goes through `prepare_outbound()`, which runs the rule-based redactor first. Extraction candidates are still validated against the *original* transcript, so correction works as before. | `backend/privacy/config.py`, `backend/privacy/redaction.py` | Tests check the payload sent to a fake Groq client contains no name, phone, MRN or date canary. |
| **Fully local mode.** `MEDSCRIBE_LOCAL_ONLY=1` makes every Groq client refuse to start (`OutboundBlocked`). Correction runs on the offline backend (`backend/local`: rule extractor + trigram retriever over the committed dictionary; no Postgres, no model download). The API and CLI entry points set `HF_HUB_OFFLINE=1`, and SOAP generation is skipped because it needs the cloud LLM. | `backend/privacy/config.py`, `backend/correction/service.py`, `backend/api/main.py`, `backend/pipeline.py` | Tests check local-only mode never constructs a Groq client and that `_get_client()` raises in all three modules. |
| **Second-line log filter.** `configure_logging()` adds a filter to the root handlers that redacts identifiers in every record and drops exception tracebacks, whose messages can echo input. | `backend/privacy/safe_logging.py` | Unit test on the filter. |
| **Audit DB does not keep the full transcript by default.** `transcript_text` is stored only if `MEDSCRIBE_AUDIT_STORE_TRANSCRIPT=1`, and then redacted. Review packages need it, so that workflow must opt in. | `backend/extraction/audit_log.py` | Test checks the default stores `NULL` and the opt-in stores redacted text. |
| Error responses from the API carry only the exception type. | `backend/api/main.py` | n/a |

Redaction patterns: email, URL, IP, phone/fax, SSN, MRN and labelled
account/policy/member numbers, full and month-day dates, street addresses,
state + ZIP, ages over 89, and names that follow an honorific (`Mr`, `Mrs`,
`Ms`, `Dr`…) or an explicit label (`Name:`, `Patient name:`, `my name is`).

## What this does NOT cover

* **Redaction is pattern matching, not de-identification.** It misses names
  with no cue word ("Rosa said…"), first names on their own, nicknames, cities
  and other place names, employers, rare date or ID formats, and anything
  spoken in words. ASR often writes phone numbers as "four one five…", and
  these are not caught. It is not a Safe Harbor or Expert Determination
  de-identification. Presidio or a clinical de-identification model would
  catch more, but neither is integrated.
* **Clinical content still goes to Groq** when local-only mode is off. Only
  the identifiers above are removed. The remaining text can still identify a
  person in context (rare condition plus a date plus a town). There is no
  business associate agreement or data-processing agreement with any
  provider in this repo.
* **Data at rest is not encrypted.** SQLite files under `eval_data/` hold the
  extracted spans (`raw_term`) and the full SOAP structure and note text
  (`soap_audit_log`), plus reviewer notes (`human_reviews`). There is no
  access control, retention policy or deletion workflow, and no backup
  strategy (TECHNICAL_DEBT #5).
* **Identifiers in metadata.** The API builds `transcript_id` from the upload
  file name, which may contain a patient name, and stores it in the audit DBs.
  Uploaded audio is written to a temp file (deleted after processing).
* **The API has no authentication.** It returns the raw and corrected
  transcript to the browser, and CORS is limited to localhost only.
* **Console output is not covered.** `backend/pipeline.py` prints the raw
  and corrected transcript and the SOAP note to stdout by design, and the
  transcription CLI prints the transcript.
* **Third-party libraries' own logging and printing** (uvicorn access logs,
  model loaders) are not audited. The log filter only applies to handlers
  configured through `configure_logging()`.
* **The static log check is name-based.** It catches `log.*` calls that pass
  known transcript-derived variables, or f-strings built from them. Text
  routed through a renamed variable, `print`, or a third-party logger would
  not be caught. The canary tests cover the main runtime paths, not every
  code path.
* **Local-only mode is not a sandbox.** It disables this project's own
  network calls; it does not stop other code in the process from opening
  sockets. Model weights must already be cached. The offline correction
  backend is also much weaker than the Groq + MiniLM stack (see
  `docs/RESULTS.md`).
* The frontend, deployment (`docs/DEPLOYMENT.md`) and the archived scripts
  were not reviewed for PHI handling.
