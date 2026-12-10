"""Fine-tune MiniLM-L6 as a classifier.

M1 trains it on gold labels only. M2 reuses `train_student` with teacher soft labels
(`soft_targets`, `kd_weight`, `temperature`) to distil the teacher; with kd_weight=0 the loss is
plain cross-entropy, so the M1 model is exactly the "no distillation" ablation.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from downshift.labels import NUM_LABELS

STUDENT_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 64


@dataclass
class StudentConfig:
    epochs: int = 8
    lr: float = 1e-4
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    kd_weight: float = 0.0  # 0 = gold cross-entropy only
    temperature: float = 2.0
    seed: int = 0
    log: list = field(default_factory=list)


def length_batches(texts: list[str], batch_size: int, gen: torch.Generator, pool: int = 50) -> list[torch.Tensor]:
    """Shuffled batches of similar-length texts, so padding (and wasted compute) stays small.

    The data is shuffled, cut into pools of `pool` batches, each pool is sorted by word count and
    split into batches, and the batch order is shuffled again. Every example appears once per epoch.
    """
    perm = torch.randperm(len(texts), generator=gen)
    lengths = torch.tensor([len(t.split()) for t in texts])
    batches = []
    step = batch_size * pool
    for i in range(0, len(perm), step):
        chunk = perm[i : i + step]
        chunk = chunk[torch.argsort(lengths[chunk], stable=True)]
        batches += list(chunk.split(batch_size))
    order = torch.randperm(len(batches), generator=gen)
    return [batches[j] for j in order]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_student(num_labels: int = NUM_LABELS):
    tok = AutoTokenizer.from_pretrained(STUDENT_ID)
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT_ID, num_labels=num_labels)
    return tok, model


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], batch_size: int = 128, device: str = "cpu") -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def train_student(
    train_texts: list[str],
    train_y: np.ndarray,
    val_texts: list[str],
    val_y: np.ndarray,
    cfg: StudentConfig,
    soft_targets: np.ndarray | None = None,
    device: str = "cpu",
    kd_rows: np.ndarray | None = None,
):
    """Train with AdamW + linear warmup/decay; keep the epoch with the best validation accuracy.

    kd_rows (bool per training row) switches to per-row losses: rows marked True are trained only on
    the KL to their soft target (unlabelled transfer queries), the rest only on gold cross-entropy.
    Each batch's loss is the mean over its rows. cfg.kd_weight is ignored in this mode.
    """
    set_seed(cfg.seed)
    tok, model = load_student()
    model.to(device)
    n = len(train_texts)
    steps = cfg.epochs * ((n + cfg.batch_size - 1) // cfg.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = max(1, int(cfg.warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm)))
    )
    y_t = torch.as_tensor(np.asarray(train_y), dtype=torch.long).to(device)
    soft_t = None if soft_targets is None else torch.as_tensor(soft_targets, dtype=torch.float32).to(device)
    kd_t = None if kd_rows is None else torch.as_tensor(np.asarray(kd_rows), dtype=torch.bool).to(device)
    gen = torch.Generator().manual_seed(cfg.seed)

    best_acc, best_state, best_epoch = -1.0, None, -1
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            enc = tok([train_texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            idx = idx.to(device)
            logits = model(**enc).logits
            if kd_t is not None:
                loss = masked_kd_loss(logits, y_t[idx], soft_t[idx], kd_t[idx], cfg.temperature)
            else:
                loss = F.cross_entropy(logits, y_t[idx])
            if kd_t is None and cfg.kd_weight > 0:
                t = cfg.temperature
                kd = F.kl_div(
                    F.log_softmax(logits / t, dim=-1), _soften(soft_t[idx], t), reduction="batchmean"
                ) * (t * t)
                loss = (1 - cfg.kd_weight) * loss + cfg.kd_weight * kd
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val_acc = float((predict_proba(model, tok, val_texts, device=device).argmax(1) == val_y).mean())
        cfg.log.append({"epoch": epoch, "train_loss": total / n, "val_acc": val_acc, "sec": time.time() - t0})
        if val_acc > best_acc:
            best_acc, best_state, best_epoch = val_acc, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    return tok, model, {"best_epoch": best_epoch, "best_val_acc": best_acc}


def masked_kd_loss(logits: torch.Tensor, y: torch.Tensor, soft: torch.Tensor, kd_mask: torch.Tensor, t: float) -> torch.Tensor:
    """Per-row loss: T^2 * KL(soften(soft) || softmax(logits / T)) where kd_mask, else gold cross-entropy; batch mean."""
    m = kd_mask.float()
    ce = F.cross_entropy(logits, y, reduction="none")
    kd = F.kl_div(F.log_softmax(logits / t, dim=-1), _soften(soft, t), reduction="none").sum(-1) * (t * t)
    return ((1 - m) * ce + m * kd).mean()


def _soften(proba: torch.Tensor, t: float) -> torch.Tensor:
    """Re-temper teacher probabilities: softmax(log p / t)."""
    return torch.softmax(torch.log(proba.clamp_min(1e-12)) / t, dim=-1)
