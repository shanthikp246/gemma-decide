"""Score an instruction-tuned decoder, with no training, on the same questions.

The readout is the plainest one there is: list the options as A, B, C..., and read the model's own
next-token logits for those letters at the position where it would start its reply. One forward
pass, nothing generated. As for the stock encoder, one temperature per question type is fitted on
the calib split; no weight changes.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load
from .evaluate import metrics
from .jevbench import TIERS, check_unseen, load_items
from .model import pick_device
from .prompt import state_text
from .stock import by_task, fit

LETTERS = [chr(65 + i) for i in range(26)]


def prompt_for(state, q) -> str:
    lines = [f"{c}. {n}: {d}" if d else f"{c}. {n}" for c, (n, d) in zip(LETTERS, q.options)]
    return (f"{state_text(state)}\n\nQuestion: {q.instructions}\n" + "\n".join(lines)
            + "\n\nReply with only the letter of the best answer.")


class Decoder:
    def __init__(self, name: str, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = pick_device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.net, info = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"weights missing from {name}: {sorted(info['missing_keys'])[:5]}")
        self.net.to(self.device).eval()
        ids = [self.tok(c, add_special_tokens=False)["input_ids"] for c in LETTERS]
        if any(len(i) != 1 for i in ids):
            raise RuntimeError("the tokenizer splits a single letter")
        self.letters = [i[0] for i in ids]

    @torch.no_grad()
    def logits(self, state, q) -> np.ndarray:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt_for(state, q)}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        z = self.net(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        return z[self.letters[: len(q.options)]].cpu().numpy().astype(np.float64)

    def records(self, rows) -> list[dict]:
        return [{"task": x["task"], "type": q.type, "z": self.logits(x["state"], q), "y": np.array(q.target)}
                for x in rows for q in x["questions"]]


def pick(rows, per_task, seed=0):
    """Up to `per_task` rows of each task, keeping questions that fit on 26 letters."""
    g = defaultdict(list)
    for x in rows:
        qs = [q for q in x["questions"] if len(q.options) <= 26]
        if qs:
            g[x["task"]].append({**x, "questions": qs})
    r = random.Random(seed)
    return [x for _, v in sorted(g.items()) for x in r.sample(v, min(per_task, len(v)))]


def decoder(args):
    data = Path(args.data)
    jb = load_items(data / "jevbench")
    check_unseen(jb, data)
    m = Decoder(args.model, args.device)
    temps = fit(m.records(pick(load(data / "calib.jsonl"), args.calib_per_task)))
    recs = m.records(jb)
    rep = {"model": args.model, "readout": "letter logits, no training", "temperature": temps,
           "jevbench": {"all": metrics(recs, temps), **{t: metrics([r for r in recs if r["task"] == t], temps) for t in TIERS}}}
    print(f"\n{args.model}, NO TRAINING\nJevBench public items: " + "  ".join(f"{k} {v['acc']:.3f}" for k, v in rep["jevbench"].items())
          + f"  ece {rep['jevbench']['all']['ece']:.3f}", flush=True)
    for split, title in (("transfer", "NEW TASKS"), ("test", "TRAINED TASKS")):
        rep[split] = by_task(m.records(pick(load(data / f"{split}.jsonl"), args.per_task)), temps)
        print(f"\n{title} (sample of up to {args.per_task} rows each)\n{'task / type':32s}{'n':>6}{'acc':>8}{'ece':>8}")
        for k, v in rep[split].items():
            print(f"{k:32s}{v['n']:6d}{v['acc']:8.3f}{v['ece']:8.3f}")
        print(f"{'mean over tasks':38s}{np.mean([v['acc'] for v in rep[split].values()]):8.3f}{np.mean([v['ece'] for v in rep[split].values()]):8.3f}", flush=True)
    path = Path(args.json or data / f"decoder-{args.model.split('/')[-1]}.json")
    path.write_text(json.dumps(rep, indent=2))
