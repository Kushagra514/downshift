# M2c distillation on an unlabelled transfer set

Transfer set: 4,645 CLINC150 queries from 31 banking / credit-card intents (CLINC labels unused; none overlap Banking77). The Qwen2.5-1.5B teacher labels them with Banking77 intents: mean top probability 0.68, 33% above 0.9, 76 distinct intents predicted.

| Student (MiniLM-L6) | Seeds | Test accuracy | vs gold-only control (95% paired CI) | ECE | AURC | CRC ε=2%: escalated / cascade accuracy |
|---|---:|---|---|---:|---:|---|
| gold (control) | 5 | 0.9213 ± 0.0052 | – | 0.049 | 0.0139 | 0.190 / 0.9381 |
| transfer_kd | 5 | 0.9219 ± 0.0035 | +0.06 pts (-0.30 to +0.43) | 0.033 | 0.0192 | 0.198 / 0.9374 |
| transfer_hard | 5 | 0.9170 ± 0.0028 | -0.43 pts (-0.82 to -0.03) | 0.048 | 0.0158 | 0.217 / 0.9358 |
