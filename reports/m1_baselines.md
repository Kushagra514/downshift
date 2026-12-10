# M1 baselines on Banking77

Train 8,997 / validation 1,000 / test 3,080 queries (6 train rows that duplicate test queries were dropped). Hyperparameters were picked on validation; every number below is on the untouched test set.

| Model | Accuracy (95% CI) | Macro-F1 | NLL | ECE | AURC | Coverage at 1% / 2% / 5% error | p50 latency (1 thread) | Parameters |
|---|---|---:|---:|---:|---:|---|---:|---:|
| B0 majority class | 0.0130 (0.0094–0.0172) | 0.0003 | 4.384 | 0.006 | 0.9828 | 0.00 / 0.00 / 0.00 | – | – |
| B1 TF-IDF + logistic regression | 0.9136 (0.9039–0.9231) | 0.9138 | 0.403 | 0.098 | 0.0152 | 0.63 / 0.78 / 0.91 | 2.0 ms | 2,765,532 |
| B2 frozen MiniLM embeddings + LR | 0.9279 (0.9188–0.9367) | 0.9277 | 0.309 | 0.076 | 0.0107 | 0.76 / 0.84 / 0.96 | 9.9 ms | 22,742,861 |
| B3 MiniLM fine-tuned on gold labels (5 seeds, mean) | 0.9234 ± 0.0023 (sd, 5 seeds) | 0.9234 | 0.334 | 0.048 | 0.0142 | 0.56 / 0.77 / 0.95 | 7.4 ms | 22,742,861 |

B3 per seed (test accuracy, best epoch by validation):

- seed 0: 0.9208, 64 min on CPU (training log lost to a reboot; metrics recomputed from the saved test predictions)
- seed 1: 0.9263, 28 min on CPU (training log lost to a reboot; metrics recomputed from the saved test predictions)
- seed 2: 0.9244, 31 min on CPU (training log lost to a reboot; metrics recomputed from the saved test predictions)
- seed 3: 0.9214, best epoch 4, val 0.9280, 28 min on CPU
- seed 4: 0.9240, best epoch 5, val 0.9310, 25 min on CPU

**How to read this.** *Coverage at x% error* is the largest share of test queries a model could keep, most confident first, while its error on the kept ones stays at or below x%. It is measured on the test set itself, so it is an optimistic ranking score, not a guarantee; choosing the cut-off on held-out data with a guarantee is milestone 3. Training times vary with what else the laptop was running. ECE uses 15 equal-width bins. Latency is batch size 1 on one CPU thread (x86_64, torch 2.15.0+cu132, GPU used: False).
