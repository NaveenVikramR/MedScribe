# Experimental: NER-based extraction (not used in production)

`backend.correction.extractor` (the production extraction path used by
`correct_transcript()`) uses a Groq-hosted LLM (default `openai/gpt-oss-120b`) for medical-term
extraction. This folder holds an alternative implementation —
`MedicalNERExtractor`, backed by the `Clinical-AI-Apollo/Medical-NER`
transformers model — that was A/B'd against it using the same eval
framework (`backend.evaluation.runner.run_eval`).

**Outcome**: Groq won on extraction reliability. The NER model
under-extracted compared to the LLM approach and didn't justify the extra
local model weight/inference cost over a cloud call. This code is kept
because the comparison itself — and the eval framework that made the
comparison cheap to run — is part of the project's evidence, not because
this path is wired into the running app.

## Running the comparison

```bash
python -m backend.extraction.experimental.run_comparison
```

Requires `transformers` + `torch` (already in `requirements.txt`, under the
"ML — optional" section) and downloads `Clinical-AI-Apollo/Medical-NER` from
HuggingFace on first run. No additional model weights are vendored in this
repo.
