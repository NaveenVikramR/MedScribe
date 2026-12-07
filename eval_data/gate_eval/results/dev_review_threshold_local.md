# Review-threshold sensitivity on DEV (local backend), at the chosen auto-correct thresholds

Descriptive only; the review threshold stays at the legacy 0.80. It does not change what is auto-corrected, only whether a non-auto-corrected candidate is sent to review or silently ignored.

| review threshold | review rate | ignored rate | correctable left silent |
|---|---|---|---|
| 0.50 | 80.6% | 12.4% | 24.1% |
| 0.55 | 60.1% | 32.8% | 29.8% |
| 0.60 | 53.5% | 39.4% | 39.8% |
| 0.65 | 27.7% | 65.2% | 50.8% |
| 0.70 | 14.9% | 78.0% | 57.6% |
| 0.75 | 8.7% | 84.2% | 67.0% |
| 0.80 (used) | 3.8% | 89.1% | 75.4% |
