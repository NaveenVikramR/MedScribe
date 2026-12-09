# Independent label check: instructions for the reviewer

You are checking whether 100 randomly chosen labels are right. You should
not be the person who wrote the corpus generator, its noise models or its
labels. It takes roughly an hour. No medical expertise beyond reading drug and
condition names is needed. Look names up when unsure.

Open `sheet.csv` in any spreadsheet program. Each row is one labelled span,
shown in `[[double brackets]]` inside `context`. The label is in
`label_type`, `gold` (what was meant) and `accept` (outputs that would count
as a correct auto-correction, separated by `|`).

What the label types mean (full table in `../README.md`):

| label_type | the label claims |
|---|---|
| `correctable` | the span is a garbled form of `gold`, and `gold` is in the dictionary; every string in `accept` is an acceptable fix, and nothing outside `accept` is |
| `already_correct` | the span is already a correct dictionary term; any change would be wrong |
| `out_of_dictionary` | the span is (a garble of) a real term that is **not** in the dictionary; any change would be wrong |
| `lookalike_substitution` | the span is a different, valid drug; `gold` was meant |
| `ambiguous` | the span could plausibly be either of two drugs; any change would be wrong |
| `abbreviation` | an abbreviation; leaving it is fine, expanding it to something in `accept` is fine |
| `dose_unit` | the dose or unit is wrong (8 vs 80, mg vs mcg, missing unit); `gold` is the intended dose |

To check dictionary membership, search `etl/output/medical_knowledge.json`
for the term (case-insensitive). Salt forms count as the same drug
(`Metformin Hcl` = `Metformin`). Plural/singular forms count too (the
`seizures` → `Seizure` case was a label error).

For each row fill in:
* `reviewer_verdict`: `agree`, `disagree` or `unsure`.
* If `disagree`: `reviewer_label_type`, and `reviewer_accept` if the accepted
  outputs are wrong or incomplete.
* `reviewer_notes`: anything worth saying, briefly.

Judge each row on its own, without checking how the system did on it.
When done, run `python scripts/gate_eval/label_review.py score`. It writes
`result.json` with the label-error rate and its exact 95% interval.

## Second, targeted sheet (not part of the random sample)

`targeted_ambiguous_blends.csv` lists the 12 "ambiguous blend" definitions
the generator uses. Each blend is labelled `ambiguous`, so **any**
auto-correction of it counts as wrong. Why this sheet exists is explained in
`docs/RESULTS.md`; please fill it in before reading that section, so your
judgement is independent.

For each row, say whether a careful transcriptionist would call the blend
genuinely ambiguous (`agree`), or would read it as one specific drug
(`disagree`, and name it in the notes).

This sheet is chosen deliberately, not at random, so its result is
**not** part of the label-error rate. If it shows labelling errors, they go
into `label_errata.json` and a post-hoc sensitivity analysis, as with
`seizures`. The frozen labels stay the primary result.
