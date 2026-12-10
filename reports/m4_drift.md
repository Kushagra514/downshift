# M4 drift: the guarantee under label shift

Student `S_kd_mix_seed0`, teacher `teacher15_seed0`, target ε = 0.03 (teacher-disagreement loss), 200 re-splits per shift level. The live mix is tilted towards intents the student finds hard; beta = 0 is no shift.

| beta | Stale CRC: mean error | Stale: escalated | Recalibrated on 300 live queries: mean error | Recalibrated: escalated |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0300 | 0.146 | 0.0288 | 0.158 |
| 0.5 | 0.0347 | 0.357 | 0.0259 | 0.379 |
| 1.0 | 0.0460 | 0.819 | 0.0064 | 0.862 |
| 1.5 | 0.0462 | 0.898 | 0.0019 | 0.944 |
| 2.0 | 0.0486 | 0.904 | 0.0011 | 0.952 |

Recalibration uses teacher answers as labels, so it can run continuously in production; its window of 300 queries limits how small a target it can certify (ε ≥ 1/(n+1) ≈ 0.0033).
