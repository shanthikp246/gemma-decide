from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch

from .data import load
from .evaluate import run_model, summarize
from .model import DecisionModel, collate, decision_loss, pick_device
from .prompt import TYPES, Encoder, shuffled


def batch_of(enc: Encoder, rows, pad_id, device, rng=None, max_state=1024):
    packed, targets, types = [], [], []
    for x in rows:
        qs, orders = x["questions"], None
        if rng:
            qs, orders = zip(*(shuffled(q, rng, spread=0.5) for q in qs))
        packed.append(enc.pack(enc.state(x["state"], max_state), list(qs), orders))
        targets += [q.target for q in qs]
        types += [TYPES.index(q.type) for q in qs]
    b = collate(packed, pad_id, device)
    n = b["slots"].shape[1]
    t = torch.tensor([x + [0.0] * (n - len(x)) for x in targets], device=device)
    return b, t / t.sum(-1, keepdim=True), torch.tensor(types, device=device)


def save_whole(model, path: Path, tok, meta):
    """Write next to the target, then swap, so an interrupted job never leaves half a checkpoint."""
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    model.save(tmp, tok, meta)
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


class Sampler:
    """Endless stream of batches. Tasks are drawn by sqrt(size), so big datasets don't swamp the
    small ones, and batches group rows of similar length under a token budget."""

    def __init__(self, rows, enc, budget, rng, max_state):
        self.by_task = defaultdict(list)
        for x in rows:
            self.by_task[x["task"]].append(x)
        self.tasks = sorted(self.by_task)
        self.weights = [math.sqrt(len(self.by_task[t])) for t in self.tasks]
        self.enc, self.budget, self.rng, self.max_state = enc, budget, rng, max_state

    def _len(self, x):
        s = len(self.enc.state(x["state"], self.max_state))
        return s + sum(len(self.enc.question(q)[0]) for q in x["questions"])

    def __iter__(self):
        while True:
            pool = [self.rng.choice(self.by_task[t]) for t in self.rng.choices(self.tasks, self.weights, k=512)]
            pool = sorted(((self._len(x), i, x) for i, x in enumerate(pool)), key=lambda p: p[:2])
            batches, cur = [], []
            for n, _, x in pool:  # ascending, so n is the padded length
                if cur and n * (len(cur) + 1) > self.budget:
                    batches.append(cur)
                    cur = []
                cur.append(x)
            batches.append(cur)
            self.rng.shuffle(batches)
            yield from batches


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.precision == "bf16" or (args.precision == "auto" and device.type == "cuda"):
        amp = torch.autocast(device.type, torch.bfloat16)  # never fp16: this backbone overflows it
    else:
        amp = torch.autocast(device.type, enabled=False)

    resume = out / "trainer.pt"
    if args.resume and resume.exists():
        if not (out / "last").exists():  # stopped between the two renames
            (out / "last.old").rename(out / "last")
        model, tok, _ = DecisionModel.load(out / "last")
    else:
        model, tok = DecisionModel.from_base(args.base, args.readout)
    model.to(device)
    model.backbone.embed_tokens.weight.requires_grad_(False)  # 134M of the 270M; nothing to gain
    if args.checkpointing:
        model.backbone.gradient_checkpointing_enable()
    enc = Encoder(tok, model.vocab_size)

    data = Path(args.data)
    train_rows, val_rows = load(data / "train.jsonl"), load(data / "calib.jsonl")
    val_rows = random.Random(0).sample(val_rows, min(args.val_rows, len(val_rows)))
    batches = iter(Sampler(train_rows, enc, args.batch_tokens, rng, args.max_state))

    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr, "weight_decay": 0.0}],
        weight_decay=0.01, betas=(0.9, 0.98),
    )
    warm = max(1, min(args.warmup, args.steps // 10))

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start, best = 0, math.inf
    if args.resume and resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=True)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, best = st["step"], st["best"]
        rng.seed(args.seed + start)
        print(f"resumed at step {start}")
    else:
        b, _, ty = batch_of(enc, next(batches), tok.pad_token_id, device, rng, args.max_state)
        model.eval()
        model.init_scale(b, ty)

    log = open(out / "log.jsonl", "a")
    n_train = sum(p.numel() for g in opt.param_groups for p in g["params"])
    print(f"{device} | {n_train / 1e6:.1f}M trainable | {len(train_rows):,} states | {args.steps} steps", flush=True)
    model.train()
    t0, run, seen = time.time(), 0.0, 0
    for step in range(start, args.steps):
        micro = [next(batches) for _ in range(args.accum)]
        n_q = sum(len(x["questions"]) for rows in micro for x in rows)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for rows in micro:
            b, target, ty = batch_of(enc, rows, tok.pad_token_id, device, rng, args.max_state)
            with amp:
                logits = model(b, ty)
            loss = decision_loss(logits, target, ty, args.rps).sum() / n_q  # every question counts once
            loss.backward()
            step_loss += loss.item()
        if not math.isfinite(step_loss):
            raise RuntimeError(f"loss is {step_loss} at step {step}; try --precision fp32 or a lower --lr")
        torch.nn.utils.clip_grad_norm_(body + head, 1.0)
        opt.step()
        sched.step()
        run, seen = run + step_loss, seen + 1

        done = step + 1
        if done % args.log_every == 0:
            sps = (done - start) / (time.time() - t0)
            print(f"step {done:5d}  loss {run / seen:.3f}  {sps:.2f} steps/s  about {(args.steps - done) / sps / 60:.0f} min left", flush=True)
            log.write(json.dumps({"step": done, "loss": run / seen}) + "\n")
            log.flush()
            run, seen = 0.0, 0
        if done % args.eval_every == 0 or done == args.steps:
            model.eval()
            rep = summarize(run_model(model, enc, tok.pad_token_id, val_rows, device, args.batch_tokens))
            model.train()
            m = rep["ALL"]
            print(f"  held-out rows: accuracy {m['acc']:.3f}  nll {m['nll']:.3f}  ece {m['ece']:.3f}", flush=True)
            log.write(json.dumps({"step": done, "val": m}) + "\n")
            meta = {"base": args.base, "step": done, "temperature": {t: 1.0 for t in TYPES}}
            save_whole(model, out / "last", tok, meta)
            if m["nll"] < best:
                best = m["nll"]
                save_whole(model, out / "best", tok, meta)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": done, "best": best}, resume.with_suffix(".tmp"))
            os.replace(resume.with_suffix(".tmp"), resume)
    print(f"best checkpoint: {out / 'best'}\nnext: gemma-decide calibrate {out / 'best'}")
