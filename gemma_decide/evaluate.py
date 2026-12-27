"""Scoring, calibration, and the untrained-embedding baseline."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load
from .model import BASE, DecisionModel, collate, pick_device
from .prompt import TYPES, Encoder, state_text


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


@torch.no_grad()
def run_model(model, enc, pad_id, rows, device, budget=16384, max_state=4096):
    """Returns one record per question: task, type, raw logits, target."""
    items = []
    for x in rows:
        p = enc.pack(enc.state(x["state"], max_state), x["questions"])
        items.append((len(p.input_ids), p, x))
    items.sort(key=lambda i: i[0])
    out, cur = [], []

    def flush():
        ty = torch.tensor([TYPES.index(q.type) for _, _, x in cur for q in x["questions"]], device=device)
        z = model(collate([p for _, p, _ in cur], pad_id, device), ty).float().cpu().numpy()
        i = 0
        for _, _, x in cur:
            for q in x["questions"]:
                out.append({"task": x["task"], "type": q.type, "z": z[i][: len(q.options)], "y": np.array(q.target)})
                i += 1

    for it in items:
        if cur and it[0] * (len(cur) + 1) > budget:
            flush()
            cur = []
        cur.append(it)
    if cur:
        flush()
    return out


def ece(conf, hit, bins=10):
    conf, hit = np.asarray(conf), np.asarray(hit)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[b == i].mean() - hit[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def metrics(recs, temps=None):
    """`acc` is the target probability of the option picked, so on soft targets its ceiling is
    below 1 (`ceil`). `tv` is the total variation distance to the target."""
    temps = temps or {}
    acc, conf, nll, tv, ceil, mae = [], [], [], [], [], []
    for r in recs:
        p, y = softmax(r["z"] / temps.get(r["type"], 1.0)), r["y"]
        k = int(p.argmax())
        acc.append(y[k])
        ceil.append(y.max())
        conf.append(p[k])
        nll.append(-(y * np.log(np.clip(p, 1e-12, 1))).sum())
        tv.append(abs(p - y).sum() / 2)
        if r["type"] == "score":
            lv = np.arange(len(p))
            mae.append(abs((p * lv).sum() - (y * lv).sum()))
    m = {"n": len(recs), "acc": np.mean(acc), "ceil": np.mean(ceil), "nll": np.mean(nll), "ece": ece(conf, acc), "tv": np.mean(tv)}
    if mae:
        m["mae"] = np.mean(mae)
    return {k: float(v) if k != "n" else v for k, v in m.items()}


def summarize(recs, temps=None):
    groups = defaultdict(list)
    for r in recs:
        groups[f"{r['task']} / {r['type']}"].append(r)
    rep = {k: metrics(v, temps) for k, v in sorted(groups.items())}
    rep["ALL"] = metrics(recs, temps)
    return rep


def show(rep, title):
    print(f"\n{title}\n{'task / type':34s} {'n':>6} {'acc':>6} {'ceil':>6} {'nll':>7} {'ece':>6} {'tv':>6} {'mae':>6}")
    for k, m in rep.items():
        mae = f"{m['mae']:6.3f}" if "mae" in m else "     -"
        print(f"{k:34s} {m['n']:6d} {m['acc']:6.3f} {m['ceil']:6.3f} {m['nll']:7.3f} {m['ece']:6.3f} {m['tv']:6.3f} {mae}")


def band_score(recs, T):
    """Scoring rule that counts a yes/no as right only when it commits: below 0.2 or above 0.8."""
    s = 0.0
    for r in recs:
        p, y = softmax(r["z"] / T)[0], r["y"][0]
        s += y if p > 0.8 else (1 - y) if p < 0.2 else 0.0
    return s / len(recs)


def fit_temperatures(recs, objective="nll"):
    """One temperature per question type. The objective should be the way answers get judged."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(5), 121))
    temps = {}
    for t in TYPES:
        mine = [r for r in recs if r["type"] == t]
        if not mine:
            temps[t] = 1.0
        elif objective == "band" and t == "noul":
            temps[t] = float(max(grid, key=lambda T: band_score(mine, T)))
        else:
            key = "ece" if objective == "ece" else "nll"
            temps[t] = float(min(grid, key=lambda T: metrics(mine, {t: T})[key]))
    return temps


def _load(ckpt, device):
    device = pick_device(device)
    model, tok, meta = DecisionModel.load(ckpt)
    model.to(device).eval()
    return model, tok, meta, Encoder(tok, model.vocab_size), device


def calibrate(args):
    model, tok, meta, enc, device = _load(args.checkpoint, args.device)
    recs = run_model(model, enc, tok.pad_token_id, load(Path(args.data) / "calib.jsonl"), device, args.batch_tokens)
    temps = fit_temperatures(recs, args.objective)
    before, after = metrics(recs), metrics(recs, temps)
    path = Path(args.checkpoint) / "decision.json"
    path.write_text(json.dumps({**meta, "temperature": temps, "objective": args.objective}, indent=2))
    print("temperature", {k: round(v, 3) for k, v in temps.items()})
    print(f"nll {before['nll']:.3f} -> {after['nll']:.3f}   ece {before['ece']:.3f} -> {after['ece']:.3f}")


def evaluate(args):
    rows = {s: load(Path(args.data) / f"{s}.jsonl") for s in ("test", "transfer")}
    if args.limit:
        rows = {s: v[: args.limit] for s, v in rows.items()}
    report = {}
    if args.checkpoint == "baseline":
        for s, v in rows.items():
            report[s] = summarize(embedding_baseline(v, args.base, args.device))
    else:
        model, tok, meta, enc, device = _load(args.checkpoint, args.device)
        for s, v in rows.items():
            report[s] = summarize(run_model(model, enc, tok.pad_token_id, v, device, args.batch_tokens), meta["temperature"])
    show(report["test"], "SEEN TASKS, UNSEEN ROWS")
    show(report["transfer"], "TASKS NEVER TRAINED ON")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


@torch.no_grad()
def embedding_baseline(rows, base=BASE, device=None, bs=64):
    """EmbeddingGemma 2 as shipped: cosine similarity between the state and each option. This is
    the bar to clear, since it needs no training. It has no notion of a question like "is the
    total above 40", so read it on the label-picking tasks."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    device = pick_device(device)
    cfg = AutoConfig.from_pretrained(base)
    cfg.vision_config = cfg.audio_config = None
    net = AutoModel.from_pretrained(base, config=cfg, dtype=torch.float32).language_model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(base)
    cache = {}

    def embed(texts):
        todo = sorted({t for t in texts if t not in cache}, key=len)
        for i in range(0, len(todo), bs):
            e = tok(todo[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
            h = net(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).last_hidden_state
            m = e["attention_mask"][..., None]
            v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy()
            cache.update(zip(todo[i : i + bs], v))

    pre = "task: classification | query: "
    texts = []
    for x in rows:
        for q in x["questions"]:
            s = pre + state_text(x["state"])
            opts = [pre + (f"{q.instructions} {n}" if q.type == "noul" else f"{n}: {d}" if d else n) for n, d in q.options]
            texts.append((x["task"], q, s, opts))
    embed([t for _, _, s, o in texts for t in (s, *o)])
    # 20 is a usual softmax sharpness for cosine scores; it affects nll and ece, not accuracy
    return [{"task": t, "type": q.type, "z": 20 * np.array([cache[s] @ cache[o] for o in opts]), "y": np.array(q.target)} for t, q, s, opts in texts]
