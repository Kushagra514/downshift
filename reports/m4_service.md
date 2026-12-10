# M4 service benchmark

600 test queries through the in-process cascade (one CPU thread, batch 1), threshold 0.7856.

| Escalated | Accuracy (sanity check, not held out) | p50 | p95 | Mean | Mean, student only | Mean, escalated |
|---:|---:|---:|---:|---:|---:|---:|
| 0.138 | 0.9317 | 12.6 ms | 2237.0 ms | 333.3 ms | 13.2 ms | 2326.7 ms |
