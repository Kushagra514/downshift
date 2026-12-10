# M3b confidence scores and per-intent risk

Gold-label loss, CRC, 100 calibration/evaluation re-splits per model (MiniLM rows pool 5 seeds). The router is fitted on half of each calibration split and CRC is calibrated on the other half.

## minilm_gold

| Score | AURC | ε=0.01: escalated / accuracy / error | ε=0.02: escalated / accuracy / error | ε=0.03: escalated / accuracy / error |
|---|---:|---|---|---|
| maxprob | 0.0140 | 0.316 / 0.9390 / 0.0097 | 0.188 / 0.9382 / 0.0195 | 0.111 / 0.9380 / 0.0300 |
| margin | 0.0137 | 0.310 / 0.9388 / 0.0097 | 0.179 / 0.9384 / 0.0196 | 0.107 / 0.9379 / 0.0300 |
| negent | 0.0152 | 0.328 / 0.9391 / 0.0097 | 0.201 / 0.9381 / 0.0195 | 0.133 / 0.9369 / 0.0299 |
| router | 0.0161 | 0.400 / 0.9389 / 0.0090 | 0.199 / 0.9391 / 0.0192 | 0.109 / 0.9383 / 0.0296 |

## tfidf_lr

| Score | AURC | ε=0.01: escalated / accuracy / error | ε=0.02: escalated / accuracy / error | ε=0.03: escalated / accuracy / error |
|---|---:|---|---|---|
| maxprob | 0.0152 | 0.283 / 0.9380 / 0.0094 | 0.203 / 0.9379 / 0.0186 | 0.147 / 0.9359 / 0.0295 |
| margin | 0.0142 | 0.271 / 0.9386 / 0.0093 | 0.184 / 0.9398 / 0.0189 | 0.126 / 0.9371 / 0.0296 |
| negent | 0.0189 | 0.358 / 0.9364 / 0.0095 | 0.257 / 0.9341 / 0.0184 | 0.197 / 0.9311 / 0.0296 |
| router | 0.0150 | 0.309 / 0.9390 / 0.0089 | 0.193 / 0.9389 / 0.0193 | 0.133 / 0.9363 / 0.0302 |

## Per-intent risk at ε = 5% (gold-only MiniLM, max-prob score)

Risk per *predicted* intent = share of that intent's evaluation queries the student kept and got wrong.

| Calibration | Escalated | Intents with risk > 5% | Worst intent risk | Worst intents |
|---|---:|---:|---:|---|
| marginal | 0.050 | 36 / 77 | 15.0% | declined_card_payment (15.0%), balance_not_updated_after_bank_transfer (14.7%), transfer_timing (14.2%) |
| mondrian | 0.523 | 0 / 77 | 3.2% | declined_cash_withdrawal (3.2%), card_not_working (3.0%), exchange_via_app (2.9%) |
