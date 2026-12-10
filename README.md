<div align="center">

# Downshift

**A small model answers most queries. A calibrated test decides when to hand the rest to a large one.**

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-distillation-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](src/downshift)
[![CI](https://img.shields.io/github/actions/workflow/status/Kushagra514/downshift/ci.yml?branch=main&style=for-the-badge&label=tests)](https://github.com/Kushagra514/downshift/actions)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=for-the-badge)](LICENSE)

**[Status](#-status) · [The idea](#-the-idea) · [Scope](#-scope-agreed-2026-12-10) · [Results](#-results) · [Next](#-whats-next) · [Decisions](#-decision-log) · [Reproduce](#-reproduce)**

</div>

> [!NOTE]
> **In one paragraph.** A 22M-parameter MiniLM answers Banking77 customer-support queries, and a
> calibrated threshold sends the ones it might get wrong to a LoRA-tuned Qwen2.5-1.5B. With Conformal Risk
> Control at a 2–3% error target, the cascade reaches **93.8%** accuracy, within the teacher-alone 95% CI
> (93.6%), while escalating only **11–19%** of queries (about 5–8x fewer teacher FLOPs). CRC kept the mean
> error at its target in every setting, up to simulation noise; a fixed "softmax ≥ 0.9" rule has no target at all. Two results went the other way and are
> reported as such: **distillation from the teacher never beat a matched control**, and **the guarantee breaks
> under label shift** unless the threshold is recalibrated. What did help the student was more in-domain text:
> LLM paraphrases of the training queries raised it by 0.4–0.7 points and cut escalation from 19% to 14%. Every number below comes from code in this repo.

## 🚦 Status
| Milestone | State |
|---|---|
| M1 Data and baselines | done: see [Results](#-results-so-far) |
| M2 Teacher fine-tune and distillation | done: the 1.5B teacher is +1.4 points over the student; in-sample distillation **lowered** accuracy (see below) |
| M2b Distillation from a cross-fitted teacher | done: did not fix it (see below) |
| M2c Distillation on an unlabelled transfer set | done: no gain (+0.06 pts, CI −0.30 to +0.43); hard teacher labels hurt slightly |
| M2d Distillation on paraphrases of the training queries | done: +0.73 pts with teacher labels, but source labels alone give +0.40; teacher's extra not significant |
| M3 Conformal cascade | done: matches the teacher's accuracy with 11–19% of queries escalated; CRC met every target up to simulation noise (see below) |
| M3b Confidence scores and per-intent risk | done: margin slightly beats max-softmax; 36/77 intents exceed a 5% target that holds on average |
| M3c Group-wise CRC | done: all 7 topic groups meet the target for +1.5–3 pts escalation; single intents still don't |
| M3d CRC per validation risk bin | done: no real gain; validation data too thin per intent |
| M4 Serving and evaluation | done: FastAPI service benchmarked; drift breaks the guarantee, recalibration restores it |
| M5 Write-up with final numbers | done (this README); open items listed under [What's next](#-whats-next) |

<p align="center"><img src="docs/cascade.svg" alt="Cascade: the MiniLM student answers when its score clears a CRC-calibrated threshold, otherwise the query goes to the Qwen2.5-1.5B teacher" width="90%"></p>

## 💡 The idea
Serving a large model on every request is expensive, but most requests are easy. A **cascade** lets a
cheap *student* answer first and **escalates** to the expensive *teacher* only when the student might be
wrong. The hard part is the escalation rule. A raw confidence cutoff ("escalate if softmax < 0.9") has
no guarantee: neural networks are often over-confident, so the error rate on the queries the student
keeps can be far above what you intended.

Downshift chooses the cutoff with **distribution-free risk control** on a held-out calibration set, so
the guarantee holds whatever the model is, provided calibration and test queries are exchangeable:

- **Conformal Risk Control** (Angelopoulos et al., 2022): the *expected* error the student adds is at most ε.
- **Learn-then-Test** (Angelopoulos et al., 2021): that error is at most ε *with probability at least 1 − δ*
  over the draw of the calibration set. It is stricter and escalates more.

Then it measures what the guarantee costs: how many queries still go to the teacher, and how much
compute that saves.

## 📐 Scope (agreed 2026-12-10)
| Piece | Choice | Why |
|---|---|---|
| Task | Intent classification, **Banking77** ([PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), CC-BY-4.0) | 77 fine-grained banking intents, 10,003 train / 3,080 test. Realistic customer-support routing, small enough for a laptop |
| Teacher | **Qwen2.5-0.5B** with LoRA and a classification head (Qwen2.5-1.5B if the GPU is available) | A real decoder LLM, fine-tuned once; its predictions are cached, so the cascade's cost is measured rather than paid repeatedly |
| Student | **MiniLM-L6** (22M parameters, `sentence-transformers/all-MiniLM-L6-v2`), distilled from the teacher's soft labels | About 20x fewer parameters than the 0.5B teacher; runs in milliseconds on a CPU |
| Cheapest tier | TF-IDF + logistic regression | The no-neural-network floor any cascade must beat |
| Escalation rule | Escalate if the student's confidence score s(x) < λ; λ chosen by CRC or LTT | λ is the only free parameter, and both methods give a finite-sample guarantee for it |
| Error definition | Primary: student wrong on a query it keeps, measured against gold labels. Secondary: student disagrees with the teacher, which needs no gold labels and so is what a live system could recalibrate on | The two answer different questions; both are reported |
| Comparison | Naive cutoff (softmax ≥ 0.9), always-student, always-teacher, oracle router | Shows what the guarantee buys and what it costs |

**Headline metrics.**
1. **Cost vs accuracy curve.** Cost is measured CPU latency per query and FLOPs, with the teacher = 1.0.
2. **Empirical error vs target.** Over 100 random calibration/test re-splits of the test set: the mean
   realised error, and how often it exceeds the target ε. CRC should exceed it about as often as chance
   allows, LTT at most δ of the time, and the naive cutoff has no such bound.
3. **Escalation rate.** The fraction of queries sent to the teacher at each ε.

**Evaluation protocol.**
- The official train set is split once into train (8,997) and validation (1,000), stratified with seed 0.
  Validation picks hyperparameters.
- Six test sentences also appear verbatim in train; those train rows are dropped, so nothing in test
  was seen in training.
- The 3,080 test queries are used only for final numbers. In M3 they are re-split 100 times into
  calibration and evaluation halves; conformal guarantees are statements about that random split.
- Trained neural models are run with **5 seeds** (mean ± sd). Intervals on single numbers and on
  differences are 95% bootstrap intervals over test queries (paired where two models are compared).

**Known limitations, stated up front.**
- Banking77 has some label noise (published audits find mislabeled and ambiguous examples), which puts a
  ceiling on every model and makes "teacher error" partly label error.
- One dataset, one language, short queries. A cascade on long-form generation would need a different
  error definition.
- Guarantees are marginal (averaged over queries), not per-intent: a rare intent can do worse than ε.
- Exchangeability is assumed. Under drift the guarantee lapses; M4 checks how fast.
- Compute is a laptop: an RTX 3050 6 GB (working since the night of 2026-12-10) and 12 CPU threads. All
  latencies in the cost metric are measured on one CPU thread at batch size 1, the same for every model.

## 🗺️ Milestones
1. **M1 Data and baselines.** Loader with checksums, fixed splits, majority / TF-IDF+LR / frozen MiniLM
   embeddings + LR / fine-tuned MiniLM on gold labels; accuracy, macro-F1, NLL, ECE, risk-coverage
   curves and CPU latency.
2. **M2 Teacher and distillation.** LoRA fine-tune of Qwen2.5 as the teacher; distil into MiniLM with
   temperature-scaled KL plus gold cross-entropy; compare against the gold-only student from M1.
3. **M3 Conformal cascade.** CRC and LTT thresholds, the naive cutoff and an oracle router; coverage and
   error over 100 re-splits; cost-accuracy frontier.
4. **M4 Serving and evaluation.** A FastAPI service running the cascade with real latency numbers;
   a drift experiment showing what happens to the guarantee when the query mix shifts.
5. **M5 Write-up.** Final README with every number and its caveat.

## 📊 Results

### M1 baselines (Banking77 test, 3,080 queries)
Full table with NLL, AURC and per-seed numbers: [`reports/m1_baselines.md`](reports/m1_baselines.md).

| Model | Accuracy (95% CI) | Macro-F1 | ECE | Coverage at 2% error* | p50 latency, 1 CPU thread |
|---|---|---:|---:|---:|---:|
| B0 majority class | 1.3% | 0.000 | – | – | – |
| B1 TF-IDF + logistic regression | 91.4% (90.4–92.3) | 0.914 | 0.098 | 0.78 | 2.0 ms |
| B2 frozen MiniLM embeddings + LR | **92.8%** (91.9–93.7) | 0.928 | 0.076 | **0.84** | 9.9 ms |
| B3 MiniLM fine-tuned, gold labels (5 seeds) | 92.3% ± 0.2 (sd) | 0.923 | **0.048** | 0.77 | 7.9 ms |

\*Share of test queries a model can keep, most confident first, with at most 2% error on those it keeps.
This is measured on the test set itself, so it ranks models but guarantees nothing; that is M3's job.

What this says, with paired bootstrap intervals over test queries (B3 averaged over its 5 seeds):
- **Pretrained sentence embeddings beat n-grams:** B2 − B1 = +1.4 points (95% CI +0.5 to +2.3).
- **Fine-tuning MiniLM did not beat a linear probe on its frozen embeddings:** B3 − B2 = −0.5 points
  (−1.2 to +0.3), so there is no significant difference either way. Fine-tuning did roughly halve the calibration
  error (ECE 0.048 vs 0.076), and calibration matters more than raw accuracy for a confidence-based cascade.
- Every model is already above 91%, so the cascade is fighting over the last 7–9% of queries, and part
  of that is label noise.

<p align="center"><img src="docs/m1_risk_coverage.svg" alt="Risk-coverage curves of the M1 baselines" width="70%"></p>

### M2 teacher and distillation
Full tables: [`reports/m2_distillation.md`](reports/m2_distillation.md).

| Teacher (LoRA r = 16, 3 epochs, GPU) | Test accuracy (95% CI) | ECE | Test / train NLL | GFLOPs per query | Latency, GPU / 1 CPU thread |
|---|---|---:|---|---:|---|
| Qwen2.5-0.5B | 92.2% (91.3–93.2) | 0.053 | 0.42 / 0.012 | 9.2 | 23 ms / 181 ms (fp32) |
| Qwen2.5-1.5B, seed 0 (used from here on) | **93.6%** (92.7–94.5) | 0.042 | 0.36 / 0.007 | 33.5 | 33 ms / 1,429 ms (bf16)* |

The 0.5B teacher was no better than the 22M-parameter student, so it was replaced by the 1.5B model,
which is +1.4 points above the student. That margin is what a cascade can recover.
**Seed spread:** two more 1.5B training seeds score 93.60% and 93.96%, so the teacher is **93.73% ± 0.20** over
3 seeds (the gold-only student: 92.13% ± 0.52 over 5). Seed 0, used everywhere below, is a typical run (93.64%), not a lucky one.
\*bf16 is slow on this CPU (no AMX), and fp32 does not fit in the free RAM, so the 1.5B CPU latency
overstates its cost. M3 reports FLOPs alongside it.

| MiniLM-L6 student, 5 seeds each, same code and GPU | Test accuracy, mean ± sd | ECE | Agreement with teacher |
|---|---|---:|---:|
| gold labels only (control) | **92.1% ± 0.5** | 0.049 | 92.6% |
| KD-mix: ½ gold CE + ½ KL to teacher (T = 2) | 91.3% ± 0.7 | **0.020** | 91.8% |
| KD-only: teacher soft labels, no gold | 90.0% ± 1.0 | 0.026 | 90.6% |

**Distillation hurt accuracy here.** Paired bootstrap against the control, over test queries with each
model's correctness averaged over its 5 seeds:
- KD-mix: **−0.9 points** (95% CI −1.2 to −0.6).
- KD-only: **−2.2 points** (−2.6 to −1.7).

It did make the student better calibrated: ECE fell from 0.049 to 0.020, which helps a confidence-based cascade.

The likely reason: the teacher's soft labels on the training queries are *in-sample*. It was fine-tuned on
exactly those queries and is almost certain on them (train NLL 0.007 vs 0.36 on test), so its "soft"
labels are nearly one-hot and carry little of the class-similarity information distillation relies on.
What remains is mostly the teacher's own fitting of label noise. The textbook setting for distillation is
a large *unlabelled* transfer set, which Banking77 does not have. The next experiment (M2b) tests this
explanation directly with a cross-fitted teacher (below).

### M2b distillation from a cross-fitted teacher: still no gain
To test the in-sample explanation, the training set was split into two stratified halves. A Qwen2.5-1.5B
teacher was trained on each half and labelled the *other* half, so every soft label comes from a teacher
that never saw that query (out-of-fold NLL 0.43 instead of 0.007).

| Student, 5 seeds | Test accuracy | vs gold-only control (95% paired CI) | AURC |
|---|---|---|---:|
| KD-mix, in-sample labels (M2) | 91.3% ± 0.7 | −0.9 (−1.2 to −0.6) | 0.019 |
| KD-mix, cross-fitted labels | 91.4% ± 0.2 | −0.8 (−1.2 to −0.4) | 0.016 |
| KD-only, cross-fitted labels | 89.5% ± 0.7 | −2.6 (−3.2 to −2.1) | 0.024 |

Cross-fitting made the KD-mix student more stable (sd 0.2 vs 0.7) and its confidence ranking better
(AURC 0.016 vs 0.019), but it is still below the gold-only student. **This test is confounded, and the
confound matters:** each fold teacher sees only half the data and scores **91.1%** on the half it labels,
which is *below* the student. So the experiment cannot separate "in-sample labels are too sharp" from
"a teacher barely better than its student has nothing to teach". The conclusion that survives: on a fully
labelled dataset of this size, with no unlabelled transfer set, distilling this teacher into MiniLM did
not improve accuracy. The cascade below therefore uses the **gold-trained** student.

### M2c distillation on an unlabelled transfer set
Full table: [`reports/m2c_transfer.md`](reports/m2c_transfer.md). M2 and M2b distilled on queries that already had
gold labels. Distillation should help most when the teacher labels *extra* queries, so here it labels **4,645 queries
from CLINC150's 31 banking and credit-card intents** ([clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos),
CC-BY-3.0; CLINC's own labels unused, exact duplicates of Banking77 queries removed). The student trains on gold
Banking77 labels plus the teacher's labels for the transfer queries (5 seeds each).

| Student (MiniLM-L6) | Test accuracy | vs gold-only control (95% paired CI) | ECE | AURC | CRC ε = 2%: escalated |
|---|---|---|---:|---:|---:|
| gold only (control) | 92.13 ± 0.52 | – | 0.049 | 0.0139 | 19.0% |
| + transfer, teacher soft labels | 92.19 ± 0.35 | **+0.06** (−0.30 to +0.43) | 0.033 | 0.0192 | 19.8% |
| + transfer, teacher top label | 91.70 ± 0.28 | −0.43 (−0.82 to −0.03) | 0.048 | 0.0158 | 21.7% |

**Still no gain.** The likely reason is domain mismatch, not distillation itself: on CLINC queries the teacher's mean top
probability is only 0.68 (33% above 0.9). Many of them, such as routing numbers, credit scores or rewards points, have no
true Banking77 intent, so the teacher spreads probability or picks a near-miss. Soft labels again improved calibration
(ECE 0.049 → 0.033) but worsened the error ranking (AURC 0.0139 → 0.0192), so the cascade escalated slightly more.

### M2d paraphrases of the training queries: the first gain, mostly from the extra text
Full table: [`reports/m2d_paraphrase.md`](reports/m2d_paraphrase.md). M2c's transfer set was off-distribution, so
here [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) rewrites every Banking77 training
query once ([`scripts/paraphrase.py`](scripts/paraphrase.py); 8,806 kept after removing exact matches with any Banking77
query; committed as [`data/processed/paraphrases.parquet`](data/processed/paraphrases.parquet)). No test text is used.
The teacher is confident on them (mean top probability 0.93, vs 0.68 on CLINC), but agrees with the source query's
label on only 78%: some paraphrases drift to a neighbouring intent, and the teacher makes some errors.

| Student (MiniLM-L6, 5 seeds each) | Test accuracy | vs gold-only (95% paired CI) | AURC | CRC ε = 2%: escalated / cascade accuracy |
|---|---|---|---:|---|
| gold only (control) | 92.13 ± 0.52 | – | 0.0139 | 19.0% / 93.81% |
| + paraphrases, teacher soft labels | 92.49 ± 0.32 | +0.36 (−0.05 to +0.78) | 0.0124 | 16.2% / 93.92% |
| + paraphrases, teacher top label | **92.86 ± 0.34** | **+0.73 (+0.35 to +1.14)** | 0.0125 | 13.8% / 94.04% |
| + paraphrases, *source query's gold label* (no teacher) | 92.53 ± 0.30 | +0.40 (+0.02 to +0.80) | **0.0115** | **13.7% / 94.30%** |

- **More in-domain text helps.** Every paraphrase variant beats the gold-only student, and the cascade needs about
  a quarter fewer escalations at the same 2% target.
- **The teacher's labels are not clearly better than the source labels.** Teacher top label minus source label is
  +0.33 pts (95% paired CI −0.11 to +0.77), and soft labels minus source label is −0.05 (−0.47 to +0.40). For the
  cascade, the source-labelled student is at least as good. So this is a win for **paraphrase augmentation**, not
  yet for distillation: the teacher's contribution is at most a few tenths of a point here.
- **When there are no source labels**, such as real unlabelled traffic, the teacher's top label is the variant that worked.

### M3 the conformal cascade
Full tables (both error definitions, every target, 5–95% bands): [`reports/m3_cascade.md`](reports/m3_cascade.md).
Teacher = Qwen2.5-1.5B (93.6%). The 3,080 test queries are re-split 100 times into calibration and evaluation
halves; MiniLM rows pool the 5 seeds (500 splits). The error counted here is "the student answered and was
wrong" (gold labels).

**Headline (gold-trained MiniLM student, CRC):**

| Target ε | Mean realised error | Escalated to teacher | Cascade accuracy | Teacher FLOPs used |
|---:|---:|---:|---:|---:|
| 1% | 0.94% | 32% | 93.9% | 33% |
| 2% | 1.91% | 19% | 93.8% | 20% |
| 3% | 2.93% | 11% | 93.8% | 12% |
| 5% | 4.94% | 5% | 93.3% | 6% |
| *teacher alone* | – | 100% | 93.6% | 100% |
| *student alone* | – | 0% | 92.1% | 1% |

- **The guarantee held, up to Monte Carlo noise.** Across every student, target and both error definitions, CRC's
  mean realised error was at most ε + 0.0002. The worst cell was 5.02% at ε = 5%, and an average over 100
  re-splits cannot resolve a gap that small.
- **Accuracy matches the teacher at a fraction of the cost.** At ε = 2–3% the cascade's accuracy (93.8%) is
  within the teacher-alone 95% CI (93.6%, 92.7–94.5) while sending only 11–19%
  of queries to it. That is roughly a 5–8x cut in teacher FLOPs.
- **It holds for every teacher seed.** With the other two 1.5B seeds as the teacher (93.60% and 93.96% alone), the
  cascade at ε = 2% scores 93.85% and 94.24%: at or above its own teacher each time, still escalating 19%.
- **Measured CPU latency agrees.** At ε = 2% the mean cost is 278 ms per query vs 1,429 ms always-teacher.
  The teacher's CPU number is in bf16 and inflated (see M2), so trust the FLOP column more.

**What the comparison methods show:**
- **A fixed "softmax ≥ 0.9" cut-off is uncontrolled.** Its realised error depends entirely on the model:
  0.03% for TF-IDF (which then escalates 46% of queries for nothing), 1.1% for the gold MiniLM, and 2.3%
  for the KD-only student. Nothing ties it to a target.
- **LTT is the stricter option.** At ε = 2% its mean error is 1.5%, and it escalates ~4 points more than CRC.
  Its "P(error > ε)" on the 1,540-query evaluation halves is 0.11–0.17 against δ = 0.1. That is not a violation:
  LTT bounds the *true* risk, and a finite evaluation half adds its own noise.
- **The finite-sample correction is small here.** A plug-in threshold (calibration error ≤ ε, no
  correction) lands almost on top of CRC: mean error 1.97–2.01% at ε = 2%. With 1,540 calibration
  queries, CRC's correction term B/(n+1) is only 0.06 points. It would matter with a few hundred.
- **Calibration error (ECE) is not what makes a good cascade student; ranking is.** The KD-mix
  student has the best ECE (0.020) but escalates *more* (25% vs 19% at ε = 2%). Its confidence ranks its
  own mistakes worse (AURC 0.019 vs 0.014).
- **An oracle router**, which escalates exactly the student's mistakes, would reach 95.9% with 8% escalation.
  That gap is what a better confidence score could still win.

<p align="center"><img src="docs/m3_risk_vs_target.svg" alt="Mean realised error vs target for CRC, LTT and plug-in" width="95%"></p>
<p align="center"><img src="docs/m3_cost_accuracy.svg" alt="Cost vs accuracy as the escalation threshold sweeps" width="70%"></p>

### M3b which confidence score, and how uneven is the guarantee?
Full tables: [`reports/m3b_scores.md`](reports/m3b_scores.md) (CRC, gold-label loss, 100 re-splits, MiniLM pooled over 5 seeds).

| Score driving the cascade | AURC (lower = ranks errors better) | Escalated at ε = 2%, MiniLM | Escalated at ε = 2%, TF-IDF |
|---|---:|---:|---:|
| max softmax (M3) | 0.0140 | 18.8% | 20.3% |
| **margin** (top-1 − top-2) | **0.0137** | **17.9%** | **18.4%** |
| negative entropy | 0.0152 | 20.1% | 25.7% |
| learned router (logistic regression) | 0.0161 | 19.9% | 19.3% |

All four meet the target, so the score only changes the cost. **Margin is a small, free improvement**:
about 1–2 points less escalation at the same error. The learned router did *not* win. It has to spend half
of each calibration split on fitting, which leaves CRC fewer points, and its error ranking came out worse.
The service supports either score (`python scripts/calibrate.py --score margin`); on the deployed config
(teacher-disagreement loss, ε = 3%) margin escalates 9.2% vs 9.3%, so the default stays max-softmax.

**The guarantee is an average over intents, and the average hides a lot.** At ε = 5% (gold MiniLM, max softmax):

| Calibration | Escalated | Predicted intents with error > 5% | Worst intent |
|---|---:|---:|---|
| one threshold for all queries (marginal CRC) | 5.0% | **36 of 77** | `declined_card_payment`: 15.0% |
| one threshold per predicted intent ("Mondrian" CRC) | **52.3%** | 0 of 77 | 3.2% |

Per-intent guarantees are affordable only with far more calibration data: with ~20 calibration queries per
intent, CRC's correction term alone is about 5%, so it escalates half of all traffic. A realistic middle
ground is to group similar intents, or to set a stricter ε for the intents where a mistake is costly.

**A middle ground: one threshold per topic group** ([`reports/m3c_groups.md`](reports/m3c_groups.md)). The 77 intents
are put into 7 groups by keywords in their names (card, transfer, top-up, cash, exchange, identity, payment), fixed in
advance. CRC is then calibrated inside each group:

| ε | Calibration | Escalated | Groups over ε (of 7) | Worst group | Intents over ε (of 77) |
|---|---|---:|---:|---|---:|
| 5% | one threshold | 5.0% | 3 | transfer 7.6% | 36 |
| 5% | per group | 6.5% | **0** | card 4.9% | 35 |
| 5% | per intent | 52.7% | 0 | 1.8% | 0 |
| 3% | one threshold | 11.3% | 3 | transfer 4.1% | 35 |
| 3% | per group | 14.5% | **0** | card 2.9% | 31 |
| 3% | per intent | 100% (too little data: every query escalated) | 0 | 0% | 0 |

Per-group calibration is cheap: 1.5–3 more points of escalation buy a guarantee for every topic group. But it
does almost nothing for single intents, whose errors are spread unevenly within each group.

**Learned risk bins don't fix it either** ([`reports/m3d_riskbins.md`](reports/m3d_riskbins.md), seed-0 student only).
Grouping intents by the student's error rate on the 1,000-query validation split (4 bins, validation error 1.7% to
12.9%) gives about the same result as one threshold: 31 vs 33 intents over a 5% target, and 27 vs 32 at 3%. With
about 13 validation queries per intent, those error rates are too noisy to tell which intents are risky.
Per-intent control here needs more labelled data, not a cleverer grouping.

### M4 serving and drift
**Service** ([`reports/m4_service.md`](reports/m4_service.md)): `uvicorn downshift.service:app`, with the
gold-trained student, the 1.5B teacher loaded lazily on first escalation, and the threshold from CRC at ε = 3%
on the teacher-disagreement loss (no gold labels needed). 600 test queries, one CPU thread, batch 1:

| Escalated | p50 latency | p95 latency | Mean latency | Always-teacher (CPU, bf16) |
|---:|---:|---:|---:|---:|
| 9.2% | **7.1 ms** | 1,183 ms | 158 ms | 1,429 ms |

The tail is the teacher: 9% of requests pay ~1.6 s on a CPU. On the GPU the teacher takes 33 ms per query.
The service's own accuracy (94.5%) is only a sanity check, because its threshold was calibrated on these test queries.

**Drift** ([`reports/m4_drift.md`](reports/m4_drift.md)): the live query mix is tilted towards the intents the
student finds hard (label shift of strength β), with a target of ε = 3% disagreement with the teacher, over 200 re-splits.

| β (shift) | Calibrated once: mean error | Escalated | Recalibrated on last 300 live queries: mean error | Escalated |
|---:|---:|---:|---:|---:|
| 0 | 2.98% | 9% | 2.79% | 11% |
| 1.0 | **4.23%** | 15% | 2.63% | 24% |
| 2.0 | **5.54%** | 20% | 1.75% | 35% |

The guarantee is only as good as the exchangeability behind it: under a moderate shift, the once-calibrated
threshold misses its 3% target by 1.2–2.5 points. Recalibrating on a rolling window labelled *by the teacher* restores it,
at the cost of more escalation. A production system can afford this, since the escalated queries' teacher
answers are already paid for.

<p align="center"><img src="docs/m4_drift.svg" alt="Realised error under label shift, stale vs recalibrated threshold" width="65%"></p>

## 🧭 What's next
- **Distillation on real unlabelled traffic.** Paraphrases (M2d) helped, but mostly as augmentation. Unlabelled queries
  that are *not* rewrites of labelled ones are where the teacher's labels would have to carry the gain.
- **Cascade with the paraphrase-trained student.** M3–M4 still use the gold-only student; the M2d students escalate
  about a quarter less at ε = 2%.
- **A better confidence score.** Margin beat max-softmax slightly, and a simple learned router did not (M3b). The oracle
  router reaches 95.9% with 8% escalation, so there is headroom, for example a router trained on held-out validation predictions.
- **Per-intent guarantees without escalating half the traffic:** topic groups (M3c) fix group-level but not intent-level
  error, and bins learned from validation error (M3d) barely help; this needs more labelled data per intent.

## 🧾 Decision log
| When | Decision | Why |
|---|---|---|
| 2026-12-10 | Train rows that duplicate a test query are dropped (6 rows) | Avoid test leakage |
| 2026-12-10 | Teacher batches are grouped by length and the teacher uses gradient checkpointing | CPU memory: only ~5 GB is free with the desktop running; an earlier run without these got the desktop OOM-killed |
| 2026-12-10 | Student seeds 0–2 of B3 were recovered from saved test predictions | A reboot interrupted the run after their predictions were written; their per-epoch logs are lost |
| 2026-12-10 | Teacher upgraded from Qwen2.5-0.5B to Qwen2.5-1.5B | The 0.5B teacher was no more accurate than the student, and the GPU driver started working |
| 2026-12-10 | Cascade, drift and service use the gold-trained student | Distilled students were less accurate and escalated more at the same target |
| 2026-12-10 | Added M2b: 2-fold cross-fitted teacher soft labels | In-sample distillation lowered accuracy; held-out soft labels test the most likely explanation |
| 2026-12-10 | M2d adds a source-label control on the same paraphrases | Separates the value of the teacher's labels from the value of more training text |
| 2026-12-10 | Distillation includes a gold-only control trained in the same run (GPU) | So the KD-vs-gold comparison shares device, code path and seeds; M1's CPU-trained B3 stays as the M1 baseline |

## 🔁 Reproduce
```bash
uv venv .venv && uv pip install -e ".[dev,serve]"
python scripts/fetch_data.py          # Banking77 + CLINC150 (~0.9 MB) from HuggingFace, checksum-verified
pytest
scripts/pipeline.sh                   # everything, resumable: M1 -> teachers -> distillation -> cascade -> drift -> service
scripts/m2b.sh && scripts/m4_gold.sh  # cross-fitted distillation, then drift/service with the gold student
scripts/m2c.sh && scripts/m2d.sh      # transfer sets: CLINC150 banking queries, then LLM paraphrases (+ Qwen2.5-1.5B-Instruct)
uvicorn downshift.service:app         # serve the cascade (needs artifacts/ from the runs above)
```

## 📚 References
- Casanueva et al. (2020). *Efficient Intent Detection with Dual Sentence Encoders.* (Banking77)
- Hinton, Vinyals, Dean (2015). *Distilling the Knowledge in a Neural Network.*
- Angelopoulos, Bates, Candès, Jordan, Lei (2021). *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.*
- Angelopoulos, Bates, Fisch, Lei, Schuster (2022). *Conformal Risk Control.*
- Geifman, El-Yaniv (2017). *Selective Classification for Deep Neural Networks.*
