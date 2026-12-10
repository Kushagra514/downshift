# M3d CRC per validation risk bin

Seed-0 gold MiniLM (validation accuracy 93.8%). Intents binned by smoothed validation error into 4 bins; validation error per bin: 1.7%, 3.4%, 7.0%, 12.9%. 100 re-splits.

| ε | Calibration | Escalated | Overall error | Cascade accuracy | Intents over ε (of 77) | 90th pct intent error | Worst intent |
|---|---|---:|---:|---:|---:|---:|---:|
| 5% | marginal | 5.0% | 4.97% | 93.35% | 33 | 12.1% | 17.8% |
| 5% | topic group (M3c) | 6.6% | 4.50% | 93.32% | 33 | 10.3% | 18.3% |
| 5% | val risk bin | 5.7% | 4.47% | 93.53% | 31 | 9.7% | 18.7% |
| 3% | marginal | 10.9% | 2.96% | 93.83% | 32 | 6.3% | 13.8% |
| 3% | topic group (M3c) | 13.5% | 2.61% | 93.74% | 27 | 5.8% | 12.7% |
| 3% | val risk bin | 12.2% | 2.73% | 93.82% | 27 | 6.9% | 13.8% |
