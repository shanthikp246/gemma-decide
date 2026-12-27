"""Average the trained EmbeddingGemma 2 with the stock one, weight by weight (WiSE-FT).

Training moved the model toward its practice tasks and cost it accuracy on some things the stock
model did well, BANKING77 among them. Halfway between the two sets of weights often keeps most of
the gain and gives back most of the loss, at no training cost.

The mix is fixed at half and half before anything is scored. Other mixes are printed for our own
tasks only, to show the trend. The readout parts (reserved tokens, two small matrices, scales) do
not exist in the stock model, so there are two ways to treat them, and the calib split decides:
keep them as trained, or average them with their starting values.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import load
from .evaluate import metrics, run_model
from .model import BASE, DecisionModel, pick_device
from .prompt import Encoder
from .stock import Embedder, embed_records, fit
from .words import measure, report, sample


def blend(stock: dict, trained: dict, a: float, readout: bool) -> dict:
    """a = 0 is stock, a = 1 is trained."""
    if stock.keys() != trained.keys():
        raise RuntimeError("the two models do not have the same weights")
    return {k: torch.lerp(stock[k].float(), t.float(), a) if readout or k.startswith("backbone.") else t for k, t in trained.items()}


def ordered(model, enc, pad_id, device):
    """run_model sorts by length; this gives the records back in the order of the rows."""

    def records(rows):
        fits = [i for i, x in enumerate(rows) if all(len(enc.state(x["state"])) + len(enc.question(q)[0]) <= enc.max_path for q in x["questions"])]
        recs = run_model(model, enc, pad_id, [{**rows[i], "task": i} for i in fits], device, 8192, max_state=None)
        by = {i: [] for i in range(len(rows))}
        for r in recs:
            by[r["task"]].append({**r, "task": rows[r["task"]]["task"]})
        for i in set(by) - set(fits):  # does not fit: counts as wrong
            by[i] = [{"task": rows[i]["task"], "type": q.type, "z": np.zeros(len(q.options)), "y": np.zeros(len(q.options))} for q in rows[i]["questions"]]
        return [r for i in range(len(rows)) for r in by[i]]

    return records


def average(args):
    data, out, dev = Path(args.data), Path(args.out), pick_device(args.device)
    out.mkdir(parents=True, exist_ok=True)
    size = dict(data=data, per_task=args.per_task, calib_per_task=args.calib_per_task)
    model, tok = DecisionModel.from_base(args.base, "tag")
    start = {k: v.clone() for k, v in model.state_dict().items()}
    trained = {k: v.clone() for k, v in DecisionModel.load(args.checkpoint)[0].state_dict().items()}
    model.to(dev).eval()
    records = ordered(model, Encoder(tok, model.vocab_size), tok.pad_token_id, dev)
    calib = sample(load(data / "calib.jsonl"), args.calib_per_task)

    def nll(weights):
        model.load_state_dict(weights)
        recs = records(calib)
        return metrics(recs, fit(recs))["nll"]

    a = args.mix
    options = {name: blend(start, trained, a, flag) for name, flag in (("readout as trained", False), ("readout averaged too", True))}
    cost = {name: nll(w) for name, w in options.items()}
    chosen = min(cost, key=cost.get)
    print(f"mix {a}: " + ", ".join(f"{k} {v:.3f}" for k, v in cost.items()) + f" (calib loss) -> {chosen}", flush=True)
    mixed = options[chosen]

    emb = Embedder(args.base, args.device)
    reps = {"stock": measure(lambda r: embed_records(emb, r, "state"), **size),
            "stock, question added": measure(lambda r: embed_records(emb, r, "state+question"), **size)}
    # The averaged weights used the stock way, as plain embeddings
    emb.cache.clear()
    missing, extra = emb.net.load_state_dict({k[9:]: v for k, v in mixed.items() if k.startswith("backbone.")}, strict=False)
    if extra or any("embedding_projection" not in k for k in missing):
        raise RuntimeError(f"unexpected weights: {extra} {missing}")
    reps["averaged, used as embeddings"] = measure(lambda r: embed_records(emb, r, "state"), **size)
    del emb
    for b in args.sweep:
        model.load_state_dict(blend(start, trained, b, chosen != "readout as trained"))
        reps[f"mix {b}"] = measure(records, **size, jevbench=False)
    model.load_state_dict(trained)
    reps["trained"] = measure(records, **size)
    model.load_state_dict(mixed)
    reps["averaged"] = measure(records, **size)

    model.save(out / "final", tok, {"base": args.base, "temperature": reps["averaged"]["temperature"], "mix": a, "readout_parts": chosen})
    (out / "report.json").write_text(json.dumps(reps, indent=1))
    text = report("embedding", reps, "averaged")
    (out / "final" / "report.md").write_text(text)
    print("\nSTOCK, TRAINED AND AVERAGED\n" + text, flush=True)
