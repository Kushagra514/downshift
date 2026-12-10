# M3c group-wise CRC

Topic groups (by intent name, fixed in advance): top_up (10); transfer (11); cash (7); exchange (5); card (29); identity (10); payment (5).

Gold-only MiniLM, max-prob score, 5 seeds x 100 calibration/evaluation re-splits. Risk is measured per *predicted* intent or group.

| ε | Calibration | Escalated | Overall error | Cascade accuracy | Groups over ε (of 7) | Worst group | Intents over ε (of 77) | Worst intent |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 5% | marginal | 5.0% | 5.00% | 93.31% | 3 | transfer 7.6% | 36 | 15.1% |
| 5% | group | 6.5% | 4.47% | 93.38% | 0 | card 4.9% | 35 | 14.4% |
| 5% | intent | 52.7% | 1.15% | 93.81% | 0 | exchange 1.8% | 0 | 3.0% |
| 3% | marginal | 11.3% | 2.95% | 93.82% | 3 | transfer 4.1% | 35 | 11.9% |
| 3% | group | 14.5% | 2.65% | 93.79% | 0 | card 2.9% | 31 | 10.0% |
| 3% | intent | 100.0% | 0.00% | 93.66% | 0 | cash 0.0% | 0 | 0.0% |
