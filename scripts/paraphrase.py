"""Milestone 2d, step 1: an in-distribution transfer set made of paraphrases of Banking77 training queries.

M2c's CLINC150 queries were too far from Banking77's intents for the teacher to label confidently.
Here Qwen2.5-1.5B-Instruct rewrites each training query once (sampled, temperature 0.9). Paraphrases
that match any Banking77 train/val/test query exactly (case-insensitive) or repeat another paraphrase
are dropped. Only training queries are rewritten, so no test text is used. The source query's gold
label is NOT kept: the transfer set is treated as unlabelled, and the teacher labels it in step 2.

Writes data/processed/paraphrases.parquet (text, source_index); raw generations are checkpointed to
paraphrases_raw.parquet so the run resumes in chunks.
"""

from __future__ import annotations

import argparse
import re
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from downshift.data import ROOT, load_splits

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = ROOT / "data" / "processed" / "paraphrases.parquet"
RAW = ROOT / "data" / "processed" / "paraphrases_raw.parquet"  # generation checkpoints
PROMPT = ("Rewrite this customer message to a bank's support chat so that it asks for the same thing in different "
          "words. Keep it short and natural, like a real customer typing. Reply with the rewritten message only.\n\n"
          "Message: {q}")


def clean(t: str) -> str:
    t = " ".join(t.split()).strip().strip('"').strip()
    t = re.sub(r"^(rewritten message|message)\s*:\s*", "", t, flags=re.I)
    t = re.sub(r"^(hi|hello|hey)( there)?[!,.]*\s*(what's up\?|what’s up\?)?\s*", "", t, flags=re.I)
    return t.strip().strip('"').strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    s = load_splits()
    Xtr, _ = s.arrays("train")
    Xtr = Xtr[: args.limit] if args.limit else Xtr
    done = pd.read_parquet(RAW) if RAW.exists() else pd.DataFrame({"raw": [], "source_index": []})
    start = int(done["source_index"].max()) + 1 if len(done) else 0

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(0)
    rows = done.to_dict("records")
    t0 = time.time()
    for i in range(start, len(Xtr), args.batch_size):
        batch = Xtr[i : i + args.batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True) for q in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=48, do_sample=True, temperature=0.9, top_p=0.95,
                                 pad_token_id=tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        rows += [{"raw": t, "source_index": i + j} for j, t in enumerate(texts)]
        if (i // args.batch_size) % 10 == 0 or i + args.batch_size >= len(Xtr):
            OUT.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(RAW)
            print(f"{i + len(batch)}/{len(Xtr)} {time.time() - t0:.0f}s", flush=True)

    d = pd.DataFrame(rows)
    d["text"] = d["raw"].map(clean)
    banned = {t.lower().strip() for t in s.arrays("train")[0] + s.arrays("val")[0] + s.arrays("test")[0]}
    key = d["text"].str.lower().str.strip()
    keep = (d["text"].str.split().str.len() >= 3) & (d["text"].str.len() <= 300) & ~key.isin(banned) & ~key.duplicated()
    d.loc[keep, ["text", "source_index"]].reset_index(drop=True).to_parquet(OUT)
    print(f"kept {keep.sum()} of {len(d)}")


if __name__ == "__main__":
    main()
