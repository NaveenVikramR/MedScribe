# Scripts

Reusable corpus-generation and benchmark-analysis tooling — not part of the
running app, but maintained (unlike `archive/`).

All scripts use repo-root-relative paths (e.g. `eval_data/...`), so **always
run from the repository root**:

```bash
python scripts/corpus/generate_synthetic_corpus.py
python scripts/analysis/root_cause_analysis.py
```

- `corpus/` — generates the synthetic evaluation corpus and its TTS audio
  (`generate_synthetic_corpus.py` → `select_and_plan_corpus_subset.py` →
  `generate_corpus_audio.ps1`).
- `analysis/` — reconstructs and analyzes pipeline runs against the corpus
  from already-logged audit data (no new API calls): fault-tree stage
  attribution, SOAP fact-dropping traces, regression tracing. Several of
  these import from sibling scripts in the same folder
  (`reclassify_results.py` and `rerun_affected_cases.py` both import from
  `run_corpus_pipeline_analysis.py`) — keep them together if you move
  anything.
