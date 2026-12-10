# M4 drift: the guarantee under label shift

Student `S_gold_seed0`, teacher `teacher15_seed0`, target ε = 0.03 (teacher-disagreement loss), 200 re-splits per shift level. The live mix is tilted towards intents the student finds hard; beta = 0 is no shift.

| beta | Stale CRC: mean error | Stale: escalated | Recalibrated on 300 live queries: mean error | Recalibrated: escalated |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0298 | 0.091 | 0.0279 | 0.105 |
| 0.5 | 0.0344 | 0.116 | 0.0286 | 0.149 |
| 1.0 | 0.0423 | 0.150 | 0.0263 | 0.243 |
| 1.5 | 0.0475 | 0.188 | 0.0220 | 0.314 |
| 2.0 | 0.0554 | 0.204 | 0.0175 | 0.347 |

Recalibration uses teacher answers as labels, so it can run continuously in production; its window of 300 queries limits how small a target it can certify (ε ≥ 1/(n+1) ≈ 0.0033).
