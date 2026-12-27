"""How far does EmbeddingGemma 2 get with no training at all?

Three ways to answer a question with the stock weights:

  state           embed the state, embed each option, compare. The question is ignored for choice
                  and score; for yes/no the options are "<question> yes" and "<question> no".
  state+question  embed the state and the question together, compare with each option.
  untrained       this project's own setup before the first step: one packed pass, the readout
                  token against each option's tag.

No weight is changed. One number per question type (a temperature) is fitted on the calib split,
because raw similarities are far too close together to be read as probabilities. It never changes
which option wins.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load
from .evaluate import metrics, run_model
from .jevbench import TIERS, check_unseen, evaluate_items, load_items
from .model import BASE, DecisionModel, pick_device
from .prompt import TYPES, Encoder, state_text

MODES = ("state", "state+question", "untrained")
PREFIX = "task: classification | query: "


class Embedder:
    """Sentence embeddings as the model card describes: mean over tokens, projected, unit length."""

    def __init__(self, base=BASE, device=None, budget=32768, max_tokens=8192):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        cfg = AutoConfig.from_pretrained(base)
        cfg.vision_config = cfg.audio_config = None
        self.device = pick_device(device)
        self.net = AutoModel.from_pretrained(base, config=cfg, dtype=torch.float32).language_model.to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(base)
        self.budget, self.max_tokens, self.cache, self.cut = budget, max_tokens, {}, 0

    @torch.no_grad()
    def add(self, texts):
        todo = sorted({t for t in texts if t not in self.cache})
        if not todo:
            return
        ids = self.tok(todo)["input_ids"]
        self.cut += sum(len(i) > self.max_tokens for i in ids)
        items = sorted(((i[: self.max_tokens], t) for i, t in zip(ids, todo)), key=lambda x: len(x[0]))
        batch = []
        for k, it in enumerate(items):
            batch.append(it)
            nxt = len(items[k + 1][0]) if k + 1 < len(items) else None
            if nxt is None or nxt * (len(batch) + 1) > self.budget:
                n = len(it[0])
                x = torch.tensor([i + [self.tok.pad_token_id] * (n - len(i)) for i, _ in batch], device=self.device)
                m = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in batch], device=self.device)
                h = self.net(input_ids=x, attention_mask=m).last_hidden_state
                v = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
                v = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
                self.cache.update(zip((t for _, t in batch), v))
                batch = []


def texts_for(state, q, mode):
    """(query text, one text per option)"""
    opts = [f"{n}: {d}" if d else n for n, d in q.options]
    s = state_text(state)
    if mode == "state+question":
        return PREFIX + f"{s}\n{q.instructions}", [PREFIX + o for o in opts]
    if q.type == "noul":
        opts = [f"{q.instructions} {o}" for o in opts]
    return PREFIX + s, [PREFIX + o for o in opts]


def embed_records(emb: Embedder, rows, mode) -> list[dict]:
    todo = [(x["task"], q, *texts_for(x["state"], q, mode)) for x in rows for q in x["questions"]]
    emb.add(t for _, _, s, opts in todo for t in (s, *opts))
    c = emb.cache
    return [{"task": t, "type": q.type, "z": np.array([c[s] @ c[o] for o in opts], dtype=np.float64), "y": np.array(q.target)}
            for t, q, s, opts in todo]


def fit(recs) -> dict[str, float]:
    """Temperature per question type, searched around the spread of the raw scores."""
    temps = {}
    for t in TYPES:
        mine = [r for r in recs if r["type"] == t]
        if not mine:
            temps[t] = 1.0
            continue
        grid = max(np.mean([r["z"].std() for r in mine]), 1e-9) * np.logspace(-1.5, 2, 71)
        temps[t] = float(min(grid, key=lambda T: metrics(mine, {t: T})["nll"]))
    return temps


def guesses(rows) -> dict:
    """Two scores that need no model: a random pick, and always giving the most common answer."""
    seen = defaultdict(list)
    for x in rows:
        for q in x["questions"]:
            seen[f"{x['task']} / {q.type}"].append({n: p for (n, _), p in zip(q.options, q.target)})
    out = {}
    for k, qs in sorted(seen.items()):
        total = defaultdict(float)
        for q in qs:
            for n, p in q.items():
                total[n] += p
        out[k] = {"random": float(np.mean([1 / len(q) for q in qs])), "constant": max(total.values()) / len(qs)}
    return out


def by_task(recs, temps) -> dict:
    g = defaultdict(list)
    for r in recs:
        g[f"{r['task']} / {r['type']}"].append(r)
    return {k: metrics(v, temps) for k, v in sorted(g.items())}


def measure(base, data: Path, device=None, calib_rows=3000, limit=0) -> dict:
    import random

    calib = load(data / "calib.jsonl")
    calib = random.Random(0).sample(calib, min(calib_rows, len(calib)))
    sets = {s: load(data / f"{s}.jsonl")[: limit or None] for s in ("test", "transfer")}
    jb = load_items(data / "jevbench")
    check_unseen(jb, data)
    out = {"guess": {s: guesses(v) for s, v in sets.items()}, "modes": {}}
    emb = Embedder(base, device)
    for mode in MODES:
        if mode == "untrained":
            del emb
            model, tok = DecisionModel.from_base(base, "tag")
            dev = pick_device(device)
            model.to(dev).eval()
            enc = Encoder(tok, model.vocab_size)
            score = lambda rows: run_model(model, enc, tok.pad_token_id, rows, dev, 8192)
        else:
            score = lambda rows, mode=mode: embed_records(emb, rows, mode)
        temps = fit(score(calib))
        res = {"temperature": temps, **{s: by_task(score(v), temps) for s, v in sets.items()}}
        if mode == "untrained":
            rep = evaluate_items(model, enc, tok.pad_token_id, jb, dev, temps)
            res["jevbench"] = {"all": rep["all"], **rep["tier"]}
        else:
            recs = score(jb)
            res["jevbench"] = {"all": metrics(recs, temps), **{t: metrics([r for r in recs if r["task"] == t], temps) for t in TIERS}}
            res["texts_cut_short"] = emb.cut
        out["modes"][mode] = res
        print(f"{mode}: done", flush=True)
    return out


def show(stock: dict, trained: dict[str, dict]):
    """`trained`: name -> {"test": ..., "transfer": ..., "jevbench": ...}"""
    cols = {**{m: r for m, r in stock["modes"].items()}, **trained}
    head = "".join(f"{c[:14]:>15}" for c in cols)
    cell = lambda v: f"{v:15.3f}" if v is not None else f"{'-':>15}"
    for split, title in (("test", "SEEN TASKS, UNSEEN ROWS"), ("transfer", "TASKS NEVER TRAINED ON")):
        print(f"\n{title} (accuracy)\n{'task / type':32s}{'random':>8}{'constant':>9}{head}")
        g = stock["guess"][split]
        for k in g:
            print(f"{k:32s}{g[k]['random']:8.3f}{g[k]['constant']:9.3f}" + "".join(cell(c.get(split, {}).get(k, {}).get("acc")) for c in cols.values()))
        # Averages use only the tasks that every column has, and count each task once
        for t in (*TYPES, ""):
            keys = [k for k in g if k.endswith(t) and all(k in c.get(split, {}) for c in cols.values())]
            if not keys:
                continue
            avg = lambda f: float(np.mean([f(k) for k in keys]))
            print(f"{f'mean, {t or chr(97) + chr(108) + chr(108)} ({len(keys)} tasks)':32s}{avg(lambda k: g[k]['random']):8.3f}{avg(lambda k: g[k]['constant']):9.3f}"
                  + "".join(cell(avg(lambda k: c[split][k]["acc"])) for c in cols.values()))
            if not t:
                print(f"{'mean calibration error':32s}{'':17s}" + "".join(cell(avg(lambda k: c[split][k]["ece"])) for c in cols.values()))
    print(f"\nJEVBENCH, 231 PUBLIC ITEMS (accuracy; margin about 0.06)\n{'':49s}{head}")
    for t in ("all", *TIERS):
        print(f"{t:49s}" + "".join(cell(c.get("jevbench", {}).get(t, {}).get("acc")) for c in cols.values()))


def trained_reports(runs: Path) -> dict:
    out = {}
    for d in sorted(runs.glob("*/best")):
        if (d / "report.json").exists() and (d / "jevbench.json").exists():
            rep, jb = (json.loads((d / f).read_text()) for f in ("report.json", "jevbench.json"))
            out[d.parent.name] = {**rep, "jevbench": {"all": jb["all"], **jb["tier"]}}
    return out


def stock(args):
    data = Path(args.data)
    path = Path(args.json or data / "stock.json")
    if path.exists() and not args.redo:
        res = json.loads(path.read_text())
    else:
        res = measure(args.base, data, args.device, limit=args.limit)
        path.write_text(json.dumps(res, indent=2))
    show(res, {k: v for k, v in trained_reports(Path(args.runs)).items() if k not in args.skip})
