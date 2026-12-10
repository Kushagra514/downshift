# M2d distillation on paraphrases of Banking77 training queries

Transfer set: 8,806 paraphrases of Banking77 training queries (source labels unused; exact matches with any Banking77 query removed). The Qwen2.5-1.5B teacher labels them with Banking77 intents: mean top probability 0.93, 82% above 0.9, 77 distinct intents predicted.

| Student (MiniLM-L6) | Seeds | Test accuracy | vs gold-only control (95% paired CI) | ECE | AURC | CRC ε=2%: escalated / cascade accuracy |
|---|---:|---|---|---:|---:|---|
| gold (control) | 5 | 0.9213 ± 0.0052 | – | 0.049 | 0.0139 | 0.190 / 0.9381 |
| para_kd | 5 | 0.9249 ± 0.0032 | +0.36 pts (-0.05 to +0.78) | 0.030 | 0.0124 | 0.162 / 0.9392 |
| para_hard | 5 | 0.9286 ± 0.0034 | +0.73 pts (+0.35 to +1.14) | 0.021 | 0.0125 | 0.138 / 0.9404 |
| para_src | 5 | 0.9253 ± 0.0030 | +0.40 pts (+0.02 to +0.80) | 0.026 | 0.0115 | 0.137 / 0.9430 |
