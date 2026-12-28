"""Score a checkpoint on JevBench's public items (Benchmark Heaven, MIT licence).

These 231 items are test-only: never train on them, tune on them, or pick a checkpoint with them.
The result is plain accuracy on the public items. It is not the leaderboard's JevBench Score,
which also uses sealed items, speed and cost.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from .evaluate import _load, metrics, run_model, softmax
from .prompt import Question

COMMIT = "1bcc55eb6c8cffde2306b3db03ede39b61c6152a"
URL = f"https://raw.githubusercontent.com/fstandhartinger/jevbench/{COMMIT}/datasets/public/"
TIERS = {  # tier: (file, sha256)
    "easy": ("easy.jsonl", "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b"),
    "standard": ("original.jsonl", "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180"),
    "hard": ("hard.jsonl", "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb"),
}
# Accuracy on the same 231 items, computed from the per-item outcomes the benchmark publishes in
# results/v1.2/jevbench-v1.2-per-task.json at COMMIT (September 2026). Columns: all, easy, standard, hard
REFERENCE = [
    ("GLiNER2.5 small, 74M", 0.459, 0.854, 0.417, 0.315),
    ("GLiNER2.5 multi, 287M", 0.489, 0.917, 0.444, 0.333),
    ("kev 0.5B", 0.494, 0.958, 0.486, 0.297),
    ("Laya, 421M", 0.584, 0.958, 0.694, 0.351),
    ("jeff, 576M", 0.628, 1.000, 0.750, 0.387),
    ("kev 0.6B", 0.667, 1.000, 0.806, 0.432),
    ("decider-2b", 0.710, 1.000, 0.847, 0.495),
    ("Open-Jev 9B", 0.775, 1.000, 0.903, 0.595),
    ("Jev 1.13.0", 0.866, 1.000, 0.986, 0.730),
]


def load_items(folder: Path) -> list[dict]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for tier, (name, sha) in TIERS.items():
        path = folder / name
        raw = path.read_bytes() if path.exists() else urllib.request.urlopen(URL + name, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f"{name} is not the pinned JevBench file; delete {path} and try again")
        path.write_bytes(raw)
        for line in raw.decode().splitlines():
            r = json.loads(line)
            q = Question.from_request(r["question"])
            # Gold index in our option order: yes/no, level rank, or position in the criteria
            if q.type == "noul":
                gold = ["yes", "no"].index(r["expected"])
            elif q.type == "score":
                gold = int(r["expected"])
            else:
                gold = [n for n, _ in q.options].index(r["expected"])
            q.target = [float(i == gold) for i in range(len(q.options))]
            rows.append({"task": tier, "id": r["id"], "family": r["family"], "state": r["state"], "questions": [q]})
    return rows


def check_unseen(rows, data: Path):
    """JevBench is for evaluation only. Refuse to score if any item's state is in the data that
    trains the model or fits its temperatures."""
    from .data import _key

    ours = {_key(x["state"]) for x in rows}
    for name in ("train.jsonl", "calib.jsonl"):
        if (data / name).exists():
            with open(data / name) as f:
                hits = sum(_key(json.loads(line)["state"]) in ours for line in f)
            if hits:
                raise RuntimeError(f"{hits} rows of {data / name} are JevBench items; remove them and train again")


def evaluate_items(model, enc, pad_id, rows, device, temps, budget=8192) -> dict:
    # max_state=None: a state is never silently cut short. As in the benchmark, an item that cannot
    # be run counts as wrong: an all-zero target makes every pick incorrect
    recs, too_long = [], []
    for x in rows:  # one at a time keeps each answer tied to its item; it is only 231 passes
        q = x["questions"][0]
        if len(enc.state(x["state"])) + len(enc.question(q)[0]) > enc.max_path:
            too_long.append(x["id"])
            rec = {"task": x["task"], "type": q.type, "z": np.zeros(len(q.options)), "y": np.zeros(len(q.options))}
        else:
            (rec,) = run_model(model, enc, pad_id, [x], device, budget, max_state=None)
        recs.append(rec | {"id": x["id"], "family": x["family"]})

    def group(key):
        names = dict.fromkeys(r[key] for r in recs)
        return {n: metrics([r for r in recs if r[key] == n], temps) for n in names}

    items = {}
    for r in recs:
        p = softmax(r["z"] / temps.get(r["type"], 1.0))
        items[r["id"]] = {"correct": bool(r["y"][p.argmax()]), "confidence": round(float(p.max()), 4)}
    return {
        "benchmark": "JevBench public items", "commit": COMMIT, "all": metrics(recs, temps),
        "chance": sum(1 / len(r["y"]) for r in recs) / len(recs),
        "tier": group("task"), "type": group("type"), "family": group("family"), "too_long": too_long, "items": items,
    }


def table(rep: dict) -> list[tuple]:
    t = rep["tier"]
    ours = ("THIS MODEL, 270M", rep["all"]["acc"], *(t[k]["acc"] for k in TIERS))
    return sorted([*REFERENCE, ours, ("random guessing", rep["chance"], None, None, None)], key=lambda r: r[1])


def jevbench(args):
    model, tok, meta, enc, device = _load(args.checkpoint, args.device)
    rows = load_items(Path(args.data) / "jevbench")
    check_unseen(rows, Path(args.data))
    rep = evaluate_items(model, enc, tok.pad_token_id, rows, device, meta["temperature"])
    print(f"\nJEVBENCH, {len(rows)} PUBLIC ITEMS (accuracy)\n{'':26s} {'all':>6} {'easy':>6} {'std':>6} {'hard':>6}")
    for name, *v in table(rep):
        print(f"{name:26s} " + " ".join(f"{x:6.3f}" if x is not None else "     -" for x in v))
    half = 1.96 * (rep["all"]["acc"] * (1 - rep["all"]["acc"]) / len(rows)) ** 0.5
    print(f"this model: +/- {half:.3f} (95%), ece {rep['all']['ece']:.3f}")
    if rep["too_long"]:
        print(f"{len(rep['too_long'])} items did not fit in {enc.max_path} tokens and count as wrong")
    print("by type:   " + "  ".join(f"{k} {m['acc']:.3f}" for k, m in rep["type"].items()))
    print("by family: " + "  ".join(f"{k} {m['acc']:.2f} ({m['n']})" for k, m in rep["family"].items()))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2))
