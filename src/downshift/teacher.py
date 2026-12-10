"""Teacher: Qwen2.5 with a classification head, fine-tuned with LoRA.

The head reads the hidden state of the last non-padding token (Qwen2ForSequenceClassification).
LoRA adapters go on every attention and MLP projection; the head itself is trained in full.
Predictions are cached to disk once, so later milestones never re-run the teacher to *score* it,
only to *time* it.
"""

from __future__ import annotations

import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from downshift.labels import NUM_LABELS
from downshift.student import length_batches, set_seed

TEACHER_ID = "Qwen/Qwen2.5-0.5B"
MAX_LEN = 64
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class TeacherConfig:
    model_id: str = TEACHER_ID
    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 16
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    dtype: str = "float32"  # "bfloat16" for the 1.5B model on the 6 GB GPU
    grad_checkpointing: bool = True  # trades ~30% speed for far less activation memory (laptop has ~5 GB free)
    warmup_frac: float = 0.06
    seed: int = 0
    max_steps: int | None = None  # for smoke tests
    log: list = field(default_factory=list)


def load_teacher(cfg: TeacherConfig, device: str = "cpu"):
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id, num_labels=NUM_LABELS, dtype=getattr(torch, cfg.dtype)
    )
    model.config.pad_token_id = tok.pad_token_id
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    lora = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=LORA_TARGETS, modules_to_save=["score"], task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora).to(device)
    return tok, model


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], batch_size: int = 64, device: str = "cpu") -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def train_teacher(
    train_texts: list[str],
    train_y: np.ndarray,
    val_texts: list[str],
    val_y: np.ndarray,
    cfg: TeacherConfig,
    device: str = "cpu",
    ckpt_dir=None,
):
    """AdamW on the LoRA + head parameters, linear warmup/decay. Keeps the best epoch on validation.

    With ckpt_dir, the trainable weights, optimiser, scheduler and RNG state are saved after every
    epoch, and training resumes from the last finished epoch if a checkpoint is there.
    """
    set_seed(cfg.seed)
    tok, model = load_teacher(cfg, device)
    params = [p for p in model.parameters() if p.requires_grad]
    n = len(train_texts)
    steps_per_epoch = (n + cfg.batch_size - 1) // cfg.batch_size
    steps = cfg.max_steps or cfg.epochs * steps_per_epoch
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    warm = max(1, int(cfg.warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm)))
    )
    y_t = torch.as_tensor(train_y, dtype=torch.long)
    gen = torch.Generator().manual_seed(cfg.seed)

    step, best_acc, best_state, best_epoch, start_epoch = 0, -1.0, None, -1, 0
    ckpt = None if ckpt_dir is None else Path(ckpt_dir) / "train_state.pt"
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        model.load_state_dict(st["trainable"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"])
        step, best_acc, best_state, best_epoch, start_epoch = st["step"], st["best_acc"], st["best_state"], st["best_epoch"], st["epoch"] + 1
        cfg.log[:] = st["log"]
        print(f"resumed after epoch {st['epoch']} (step {step})", flush=True)
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        total, seen = 0.0, 0
        for idx in length_batches(train_texts, cfg.batch_size, gen):
            if step >= steps:
                break
            enc = tok([train_texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            loss = F.cross_entropy(model(**enc).logits.float(), y_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            total += loss.item() * len(idx)
            seen += len(idx)
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{steps} loss {total / seen:.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
        val_acc = float((predict_proba(model, tok, val_texts, device=device).argmax(1) == val_y).mean())
        cfg.log.append({"epoch": epoch, "train_loss": total / max(1, seen), "val_acc": val_acc, "sec": time.time() - t0})
        print(f"epoch {epoch}: val_acc {val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k or "score" in k}
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            trainable = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k or "score" in k}
            torch.save({"trainable": trainable, "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
                        "step": step, "best_acc": best_acc, "best_state": best_state, "best_epoch": best_epoch,
                        "epoch": epoch, "log": cfg.log}, ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").replace(ckpt)
        if step >= steps:
            break
    model.load_state_dict(best_state, strict=False)
    return tok, model, {"best_epoch": best_epoch, "best_val_acc": best_acc, "steps": step}


def load_trained_teacher(adapter_dir, model_id: str = TEACHER_ID, device: str = "cpu", dtype: str = "float32"):
    """Base model + a saved LoRA adapter (with its trained classification head), for inference."""
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=NUM_LABELS, dtype=getattr(torch, dtype))
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device).eval()
    return tok, model
