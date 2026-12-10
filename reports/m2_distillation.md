# M2 teacher and distillation

## Teacher

| Run | Model | Test accuracy (95% CI) | Macro-F1 | NLL test / train | ECE | p50 latency (1 thread) | Train time |
|---|---|---|---:|---|---:|---:|---:|
| teacher_seed0 | Qwen/Qwen2.5-0.5B | 0.9224 (0.9133–0.9315) | 0.9223 | 0.416 / 0.012 | 0.053 | 180.6 ms | 0.1 h (cuda) |
| teacher15_seed0 | Qwen/Qwen2.5-1.5B | 0.9364 (0.9273–0.9448) | 0.9363 | 0.355 / 0.007 | 0.042 | 1428.9 ms | 0.3 h (cuda) |
| teacher15_seed1 | Qwen/Qwen2.5-1.5B | 0.9360 (0.9273–0.9445) | 0.9361 | 0.356 / 0.008 | 0.042 | 2107.5 ms | 0.2 h (cuda) |
| teacher15_seed2 | Qwen/Qwen2.5-1.5B | 0.9396 (0.9315–0.9474) | 0.9396 | 0.336 / 0.008 | 0.039 | 1666.4 ms | 0.2 h (cuda) |

Train NLL far below test NLL means the soft labels the student learns from are sharper than the teacher's held-out beliefs (they are in-sample).

## Students (MiniLM-L6, 5 seeds each)

| Student | Test accuracy, mean ± sd | Macro-F1 | NLL | ECE | AURC | Agreement with teacher |
|---|---|---:|---:|---:|---:|---:|
| gold labels only, trained on CPU (M1 B3) | 0.9234 ± 0.0023 | 0.9234 | 0.334 | 0.048 | 0.0142 | – |
| gold (kd_weight 0.0, T 2.0) | 0.9213 ± 0.0052 | 0.9214 | 0.341 | 0.049 | 0.0139 | 0.9258 |
| kd_mix (kd_weight 0.5, T 2.0) | 0.9127 ± 0.0066 | 0.9118 | 0.369 | 0.020 | 0.0190 | 0.9180 |
| kd_only (kd_weight 1.0, T 2.0) | 0.8995 ± 0.0104 | 0.8960 | 0.416 | 0.026 | 0.0227 | 0.9058 |
| kd_mix_xfit (kd_weight 0.5, T 2.0) | 0.9136 ± 0.0020 | 0.9137 | 0.350 | 0.022 | 0.0164 | 0.9208 |
| kd_only_xfit (kd_weight 1.0, T 2.0) | 0.8951 ± 0.0066 | 0.8935 | 0.441 | 0.031 | 0.0238 | 0.9036 |

Distillation gain over the gold-only student:

- **kd_mix vs gold-only control:** -0.0086 accuracy (95% paired bootstrap CI -0.0117 to -0.0056), 5 seeds each
- **kd_only vs gold-only control:** -0.0218 accuracy (95% paired bootstrap CI -0.0262 to -0.0174), 5 seeds each
- **kd_mix_xfit vs gold-only control:** -0.0078 accuracy (95% paired bootstrap CI -0.0119 to -0.0038), 5 seeds each
- **kd_only_xfit vs gold-only control:** -0.0262 accuracy (95% paired bootstrap CI -0.0319 to -0.0206), 5 seeds each

