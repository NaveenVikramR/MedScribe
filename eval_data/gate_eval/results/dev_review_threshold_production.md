# Review-threshold sensitivity on DEV (production backend), at the chosen auto-correct thresholds

Descriptive only; the review threshold stays at the legacy 0.80. It does not change what is auto-corrected, only whether a non-auto-corrected candidate is sent to review or silently ignored.

| review threshold | review rate | ignored rate | correctable left silent |
|---|---|---|---|
| 0.50 | 63.0% | 2.2% | 0.0% |
| 0.55 | 57.3% | 7.9% | 2.1% |
| 0.60 | 54.3% | 10.9% | 2.1% |
| 0.65 | 49.6% | 15.6% | 2.1% |
| 0.70 | 44.2% | 21.0% | 2.6% |
| 0.75 | 39.0% | 26.2% | 3.1% |
| 0.80 (used) | 36.8% | 28.4% | 3.7% |
