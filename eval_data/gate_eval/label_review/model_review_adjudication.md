# Automated label check: what the 9 disagreements are

Reviewer: `qwen/qwen3.8-27b`, temperature 0 (`scripts/gate_eval/label_review_model.py`).
It disagreed with 9 of the 100 sampled labels (`model_result.json`). Each
disagreement was checked against the dictionary (`etl/output/medical_knowledge.json`)
and the generator's label definitions. This is an automated check, not the human
review in `sheet.csv`.

| n | span | label | reviewer says | check | verdict |
|---|---|---|---|---|---|
| 35 | Cetirizine | lookalike_substitution (Sertraline meant) | already_correct | The generator substituted a valid drug for the one meant. That cannot be seen from the text, and that is exactly what the label type records. | label stands (reviewer misread the label type) |
| 71 | Trazodone | lookalike_substitution (Tramadol meant) | already_correct | same as #35 | label stands |
| 48 | Zolpidem | out_of_dictionary | already_correct | Zolpidem is not in the dictionary | label stands |
| 97 | oxcerbasepine | out_of_dictionary (Oxcarbazepine) | correctable | Oxcarbazepine is not in the dictionary | label stands |
| 2, 41 | trazodol | ambiguous (Trazodone / Tramadol blend) | correctable → Trazodone | depends on the blend definition | see blends |
| 18 | glipiride | ambiguous (Glipizide / Glimepiride blend) | correctable → Glipizide | depends on the blend definition | see blends |
| 46 | predazone | ambiguous (Prednisone / Prednisolone blend) | out_of_dictionary | depends on the blend definition | see blends |
| 80 | hydrochloroquine | ambiguous (Hydroxychloroquine / Hydrochlorothiazide blend) | out_of_dictionary | depends on the blend definition | see blends |

**Outside the ambiguous blends:** 0 confirmed label errors in 100. The reviewer's 4
non-blend disagreements are all reviewer mistakes. The random sheet shows only one
drug per blend (the `gold`), so a reviewer of that sheet cannot see that a blend
has two sources. That is a limitation of the sheet, for a human reviewer as well.

**Ambiguous blends** (`model_review_blends.csv`): the reviewer said each of the 12
blends reads as one specific drug. It disagreed with every row, which suggests a
systematic lean, so this is not decisive. Several of its readings rest on clear
character evidence:
* `quetapine` → Quetiapine (one letter dropped)
* `amlodarone` → Amiodarone
* `glypizide` → Glipizide
* `cartopril` → Captopril
* `hydrochloroquine` → Hydroxychloroquine

Others are weak:
* `clonating` → Clonazepam
* `predazone` → Prednisone ("more frequently prescribed")

A human should decide these. Until then, the frozen labels stay the primary result.
