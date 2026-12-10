# M4 service benchmark

600 test queries through the in-process cascade (one CPU thread, batch 1), threshold 0.6938.

| Escalated | Accuracy (sanity check, not held out) | p50 | p95 | Mean | Mean, student only | Mean, escalated |
|---:|---:|---:|---:|---:|---:|---:|
| 0.092 | 0.9450 | 7.1 ms | 1182.6 ms | 157.8 ms | 7.5 ms | 1647.8 ms |
