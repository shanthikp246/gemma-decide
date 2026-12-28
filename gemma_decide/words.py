"""Decision models from networks that already predict words.

The same experiment for two kinds of network, before and after training:

  encoder  a masked-language model such as ModernBERT-large. The prompt ends in "Answer: [MASK]".
  decoder  a chat model such as Gemma 4 E2B. The prompt ends where its reply would start.

Options are listed as A, B, C ... and the answer is read from the network's own scores for those
label tokens, at that one position. No token and no head is added, so "before" and "after" use the
same prompt, the same readout and the same questions. Only the weights differ. A temperature per
question type is fitted on the calib split in both cases.

The encoder is trained in full. The decoder is trained through a LoRA adapter.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load
from .evaluate import metrics
from .jevbench import TIERS, check_unseen, load_items
from .model import NEG, decision_loss, pick_device
from .prompt import MAX_OPTIONS, TYPES, Question, state_text
from .stock import by_task, fit

BASES = {"encoder": "answerdotai/ModernBERT-large", "decoder": "google/gemma-4-E2B-it"}
MAX_TOKENS = 8192
LORA = r".*\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"

# Published accuracy on the same 231 JevBench items (results/v1.2 per-task file of the benchmark's
# repository). Columns: all, easy, standard, hard
# Each kind is listed only next to models of about its own size
PEERS = {
    "embedding": [
        ("GLiNER2.5 multi, 287M", 0.489, 0.917, 0.444, 0.333),
        ("GLiNER2.5 base, 194M", 0.580, 0.979, 0.639, 0.369),
    ],
    "encoder": [
        ("Laya, ModernBERT-large 421M (same base)", 0.584, 0.958, 0.694, 0.351),
        ("jeff, GLiFormer 576M", 0.628, 1.000, 0.750, 0.387),
        ("open-jev, DeBERTa-v3-large", 0.524, 1.000, 0.431, 0.378),
        ("OpenDecision, ModernBERT-large zero-shot", 0.532, 0.875, 0.597, 0.342),
    ],
    "decoder": [
        ("system-one-open, Gemma 4 E2B (same base)", 0.732, 1.000, 0.931, 0.486),
        ("decider-2b", 0.710, 1.000, 0.847, 0.495),
        ("Open-Jev 2B", 0.645, 1.000, 0.764, 0.414),
        ("smalljev, MiniCPM5-2B", 0.606, 0.979, 0.681, 0.396),
    ],
}


PEERS["oumi"], PEERS["cloze"] = PEERS["decoder"], PEERS["encoder"]


def label_tokens(tok, prefix: str):
    """255 labels that are one token each: A..Z, then two-letter codes, then numbers if needed."""
    up = [chr(65 + i) for i in range(26)]
    names, ids, seen = [], [], set()
    for c in up + [a + b for a in up for b in up] + [a + b.lower() for a in up for b in up] + [str(i) for i in range(1, 1000)]:
        t = tok(prefix + c, add_special_tokens=False)["input_ids"]
        if len(t) == 1 and t[0] != tok.unk_token_id and t[0] not in seen:
            seen.add(t[0])
            names.append(c)
            ids.append(t[0])
        if len(ids) == MAX_OPTIONS:
            break
    if names[:26] != up:
        raise RuntimeError("the tokenizer splits a single letter")
    return names, ids


class WordModel:
    def __init__(self, kind: str, name: str | None = None, device=None, adapter=None):
        from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

        self.kind, self.name = kind, name or BASES[kind]
        self.device = pick_device(device)
        cuda = self.device.type == "cuda"
        self.amp = torch.autocast(self.device.type, torch.bfloat16, enabled=cuda)
        self.tok = tok = AutoTokenizer.from_pretrained(self.name)
        # The encoder is trained in full, so its weights stay in 32 bit. The decoder's are frozen
        cls, dtype = (AutoModelForMaskedLM, torch.float32) if kind == "encoder" else (AutoModelForCausalLM, torch.bfloat16 if cuda else torch.float32)
        net, info = cls.from_pretrained(self.name, dtype=dtype, output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"weights missing from {self.name}: {sorted(info['missing_keys'])[:5]}")
        if kind == "decoder" and hasattr(net.config, "text_config"):  # drop the image and audio towers
            from transformers import Gemma4ForCausalLM

            with torch.device("meta"):
                text = Gemma4ForCausalLM(net.config.text_config)
            text.model, text.lm_head = net.model.language_model, net.lm_head
            net = text
        if adapter:
            from peft import PeftModel

            net = PeftModel.from_pretrained(net, str(adapter))
        self.net = net.to(self.device).eval()
        self.names, ids = label_tokens(tok, " " if kind == "encoder" else "")
        self.labels = torch.tensor(ids, device=self.device)
        self.temps = {t: 1.0 for t in TYPES}
        if kind == "encoder":
            self.head, self.tail = [tok.cls_token_id], [tok.mask_token_id, tok.sep_token_id]
        else:
            mark = "@@CONTENT@@"
            text = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            a, b = text.split(mark)
            self.head, self.tail = (tok(s, add_special_tokens=False)["input_ids"] for s in (a, b))

    # ---- text to tokens ---------------------------------------------------------------------------
    def _ids(self, text):
        # split_special_tokens: "[MASK]" typed inside a state is plain text
        return self.tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]

    def content(self, state, q: Question, order=None) -> str:
        lines = [f"{self.names[k]}. {n}: {d}" if d else f"{self.names[k]}. {n}"
                 for k, (n, d) in enumerate(q.options[i] for i in order or range(len(q.options)))]
        end = "\nAnswer:" if self.kind == "encoder" else "\n\nReply with only the letter of the best answer."
        return f"{state}\n\nQuestion: {q.instructions}\n" + "\n".join(lines) + end

    def encode(self, state, q: Question, order=None, max_state=None):
        """Token ids, and for each option (in its own order) the index of its label."""
        if len(q.options) > len(self.names):
            raise ValueError(f"at most {len(self.names)} options")
        s = state_text(state)
        if max_state and len(s) > max_state:  # a token is at least one character
            t = self._ids(s)
            if len(t) > max_state:
                s = self.tok.decode(t[:max_state])
        at = list(range(len(q.options)))
        for shown, i in enumerate(order or at):
            at[i] = shown
        return self.head + self._ids(self.content(s, q, order)) + self.tail, at

    # ---- forward ------------------------------------------------------------------------------------
    def scores(self, seqs: list[list[int]]) -> torch.Tensor:
        """(n, vocabulary) scores at the answer position."""
        L, pad = max(map(len, seqs)), self.tok.pad_token_id
        fill = [[0] * (L - len(s)) for s in seqs]
        if self.kind == "encoder":
            ids = torch.tensor([s + [pad] * len(f) for s, f in zip(seqs, fill)], device=self.device)
            mask = torch.tensor([[1] * len(s) + f for s, f in zip(seqs, fill)], device=self.device)
            at = torch.tensor([len(s) - 2 for s in seqs], device=self.device)
            with self.amp:
                h = self.net.model(input_ids=ids, attention_mask=mask).last_hidden_state
                return self.net.decoder(self.net.head(h[torch.arange(len(seqs), device=self.device), at])).float()
        # Padding goes on the left, so the answer position is last for everyone. logits_to_keep=1
        # also lets Gemma 4 run its later layers on that single position
        ids = torch.tensor([[pad] * len(f) + s for s, f in zip(seqs, fill)], device=self.device)
        mask = torch.tensor([f + [1] * len(s) for s, f in zip(seqs, fill)], device=self.device)
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        with self.amp:
            return self.net(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def logits(self, items) -> torch.Tensor:
        """items: (ids, label index per option). Returns (n, max options), missing ones very low."""
        z = self.scores([s for s, _ in items])[:, self.labels]
        n = max(len(a) for _, a in items)
        at = torch.tensor([a + [0] * (n - len(a)) for _, a in items], device=self.device)
        ok = torch.tensor([[True] * len(a) + [False] * (n - len(a)) for _, a in items], device=self.device)
        return z.gather(1, at).masked_fill(~ok, NEG)

    # ---- scoring --------------------------------------------------------------------------------------
    @torch.no_grad()
    def _run(self, seqs, fn, budget):
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        out, i = [None] * len(seqs), 0
        while i < len(order):
            j = i + 1
            while j < len(order) and len(seqs[order[j]]) * (j - i + 1) <= budget and j - i < 256:
                j += 1
            for k, v in zip(order[i:j], fn(order[i:j])):
                out[k] = v
            i = j
        return out

    def records(self, rows, budget=16384) -> list[dict]:
        self.net.eval()
        todo = [(x["task"], q, *self.encode(x["state"], q)) for x in rows for q in x["questions"]]
        fits = [t for t in todo if len(t[2]) <= MAX_TOKENS]
        z = iter(self._run([t[2] for t in fits], lambda idx: self.logits([fits[i][2:] for i in idx]).cpu().numpy(), budget))
        out = []
        for task, q, ids, _ in todo:
            n = len(q.options)
            if len(ids) <= MAX_TOKENS:
                out.append({"task": task, "type": q.type, "z": next(z)[:n].astype(np.float64), "y": np.array(q.target)})
            else:  # does not fit: counts as wrong, as in the benchmark
                out.append({"task": task, "type": q.type, "z": np.zeros(n), "y": np.zeros(n)})
        return out

    def cloze_records(self, rows, budget=16384) -> list[dict]:
        """A second way to ask an untrained encoder: one yes/no blank per option. Slower, but it does
        not depend on the network having learned what a list of letters means."""
        yes, no = (self.tok(w, add_special_tokens=False)["input_ids"][0] for w in (" yes", " no"))
        seqs, spans = [], []
        for x in rows:
            s = state_text(x["state"])
            for q in x["questions"]:
                if q.type == "noul":
                    texts = [f"{s}\n\nQuestion: {q.instructions}\nAnswer (yes or no):"]
                else:
                    texts = [f"{s}\n\nQuestion: {q.instructions}\nProposed answer: {n}{': ' + d if d else ''}\nIs the proposed answer correct, yes or no? Answer:"
                             for n, d in q.options]
                spans.append((x["task"], q, len(seqs), len(texts)))
                seqs += [(self.head + self._ids(t))[: MAX_TOKENS - 2] + self.tail for t in texts]
        z = self._run(seqs, lambda idx: (lambda v: (v[:, yes] - v[:, no]).cpu().numpy())(self.scores([seqs[i] for i in idx])), budget)
        z = np.array(z, dtype=np.float64)
        return [{"task": t, "type": q.type, "z": np.array([z[i], 0.0]) if q.type == "noul" else z[i : i + n], "y": np.array(q.target)}
                for t, q, i, n in spans]

    # ---- use, save, load ------------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, state, questions: dict[str, dict]) -> dict:
        qs = {k: Question.from_request(q) for k, q in questions.items()}
        out = {}
        for k, q in qs.items():
            p = (self.logits([self.encode(state, q)])[0] / self.temps[q.type]).softmax(-1).tolist()
            out[k] = dict(zip((n for n, _ in q.options), p))
        return out

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.net.save_pretrained(path)
        self.tok.save_pretrained(path)
        (path / "decision.json").write_text(json.dumps({"kind": self.kind, "base": self.name, "temperature": self.temps}, indent=2))

    @classmethod
    def load(cls, path, device=None):
        if not Path(path).exists():
            from huggingface_hub import snapshot_download

            path = snapshot_download(str(path))
        meta = json.loads((Path(path) / "decision.json").read_text())
        m = cls("encoder", str(path), device) if meta["kind"] == "encoder" else cls("decoder", meta["base"], device, adapter=path)
        m.temps = meta["temperature"]
        return m


# ---- measuring ------------------------------------------------------------------------------------------
def sample(rows, per_task, seed=0):
    """The same rows every time, so that before and after are compared question by question."""
    g = defaultdict(list)
    for x in rows:
        g[x["task"]].append(x)
    r = random.Random(seed)
    return [x for _, v in sorted(g.items()) for x in r.sample(v, min(per_task, len(v)))]


def measure(records, data: Path, per_task: int, calib_per_task: int, jevbench: bool = True) -> dict:
    temps = fit(records(sample(load(data / "calib.jsonl"), calib_per_task)))
    rep = {"temperature": temps}
    if jevbench:
        jb = load_items(data / "jevbench")
        check_unseen(jb, data)
        recs = records(jb)
        rep["jevbench"] = {"all": metrics(recs, temps), **{t: metrics([r for r in recs if r["task"] == t], temps) for t in TIERS}}
        # Which items were right, for a paired comparison of before and after
        rep["right"] = [bool(r["y"][int(np.argmax(r["z"]))]) for r in recs]
    for s in ("test", "transfer"):
        rep[s] = by_task(records(sample(load(data / f"{s}.jsonl"), per_task)), temps)
    return rep


def sign_test(a, b) -> tuple[int, int, float]:
    """Items only `b` got right, items only `a` got right, and the two-sided p-value."""
    up, down = sum(y and not x for x, y in zip(a, b)), sum(x and not y for x, y in zip(a, b))
    n, k = up + down, min(up, down)
    return up, down, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def report(kind: str, reps: dict[str, dict], final: str = "trained") -> str:
    """Markdown tables: every column of `reps` next to each other, then the published models."""
    mean = lambda r, s, f, t="": float(np.mean([v[f] for k, v in r[s].items() if k.endswith(t)]))
    head = "| | " + " | ".join(reps) + " |\n|---|" + "---|" * len(reps)
    first = next(iter(reps.values()))
    out = ["## Our tasks (accuracy, each task counts once)", "", head]
    for s, title in (("test", "Trained tasks, unseen rows"), ("transfer", "New tasks")):
        for t in ("", *TYPES):
            n = sum(k.endswith(t) for k in first[s])
            if n:
                out.append(f"| {title}{', ' + t if t else ''} ({n}) | " + " | ".join(f"{mean(r, s, 'acc', t):.3f}" for r in reps.values()) + " |")
        out.append(f"| {title}, calibration error | " + " | ".join(f"{mean(r, s, 'ece'):.3f}" for r in reps.values()) + " |")
    out += ["", "## JevBench, 231 public items (accuracy, margin about 0.06)", "", "| | all | easy | standard | hard |", "|---|---|---|---|---|"]
    rows = [(f"**this model, {n}**", *(r["jevbench"][t]["acc"] for t in ("all", *TIERS))) for n, r in reps.items() if "jevbench" in r] + PEERS[kind]
    out += [f"| {n} | " + " | ".join(f"{x:.3f}" for x in v) + " |" for n, *v in sorted(rows, key=lambda r: r[1])]
    if final in reps:
        up, down, p = sign_test(first["right"], reps[final]["right"])
        out += ["", f"Against {next(iter(reps))}, {final} fixed {up} items and broke {down} (sign test p = {p:.3f}).",
                "The other models' numbers were published by the benchmark and not re-run here. Items were never used for training."]
    out += ["", "## Each task", "", head]
    for s in ("test", "transfer"):
        out += [f"| {'new: ' if s == 'transfer' else ''}{k} | " + " | ".join(f"{r[s][k]['acc']:.3f}" for r in reps.values()) + " |" for k in first[s]]
    return "\n".join(out) + "\n"


# ---- training ---------------------------------------------------------------------------------------------
class Batches:
    """Endless micro-batches under a token budget. A draw is one question of one row; tasks are drawn
    by sqrt(size). Choice options are shuffled. Score levels keep, reverse or shuffle their order."""

    def __init__(self, model, rows, budget, rng, max_state):
        self.m, self.budget, self.rng, self.max_state = model, budget, rng, max_state
        self.by = defaultdict(list)
        for x in rows:
            self.by[x["task"]].append(x)
        self.tasks = sorted(self.by)
        self.w = [math.sqrt(len(self.by[t])) for t in self.tasks]

    def draw(self, task):
        x = self.rng.choice(self.by[task])
        q = self.rng.choice(x["questions"])
        order = list(range(len(q.options)))
        r = self.rng.random()
        if q.type == "score":
            if r < 0.3:
                order.reverse()
            elif r < 0.5:
                self.rng.shuffle(order)
        else:
            self.rng.shuffle(order)
        return *self.m.encode(x["state"], q, order, self.max_state), q

    def __iter__(self):
        while True:
            pool = [self.draw(t) for t in self.rng.choices(self.tasks, self.w, k=512)]
            pool = sorted((p for p in pool if len(p[0]) <= MAX_TOKENS), key=lambda p: len(p[0]))
            out, cur = [], []
            for p in pool:
                if cur and len(p[0]) * (len(cur) + 1) > self.budget:
                    out.append(cur)
                    cur = []
                cur.append(p)
            out.append(cur)
            self.rng.shuffle(out)
            yield from out


def write(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(m: WordModel, args, out: Path, data: Path):
    """Trains for about `args.minutes`. The number of steps is set once the speed is known, and the
    learning rate then falls to its end value exactly at the last step. Resumes if interrupted."""
    torch.manual_seed(0)
    rng = random.Random(0)
    if m.kind == "decoder":
        from peft import LoraConfig, get_peft_model

        m.net = get_peft_model(m.net, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=LORA, task_type="CAUSAL_LM"))
    params = {n: p for n, p in m.net.named_parameters() if p.requires_grad}
    keep = lambda: {n: p.detach().cpu().clone() for n, p in params.items()}

    @torch.no_grad()
    def put(d):
        for n, p in params.items():
            p.copy_(d[n])

    best_file, state_file = out / "best.pt", out / "trainer.pt"
    if (out / "TRAINED").exists():
        put(torch.load(best_file, map_location="cpu", weights_only=True))
        return
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    start, total, best, spent = 0, None, math.inf, 0.0
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=True)
        put(st["params"])
        opt.load_state_dict(st["opt"])
        start, total, best, spent = st["step"], st["total"], st["best"], st["spent"]
        rng.seed(start)
        print(f"resumed at step {start} of {total}", flush=True)
    batches = iter(Batches(m, load(data / "train.jsonl"), args.batch_tokens, rng, 1024))
    val = sample(load(data / "calib.jsonl"), 40, seed=1)
    print(f"{m.device} | {sum(p.numel() for p in params.values()) / 1e6:.1f}M trainable", flush=True)

    def lr_at(s):
        if total is None:
            return min(1.0, (s + 1) / 100)
        warm = max(1, min(100, total // 10))
        return min((s + 1) / warm, 0.05 + 0.475 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm)))))

    m.net.train()
    t0, step, run = time.time(), start, []
    probe = min(25, args.steps)
    while total is None or step < total:
        if step == 5:
            t5 = time.time()
        if total is None and step == probe:
            each = (time.time() - t5) / (probe - 5) if probe > 5 else 0
            total = max(probe + 1, min(args.steps, int(args.minutes * 60 / each))) if each else args.steps
            print(f"{each:.2f} s per step, so {total} steps", flush=True)
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_at(step)
        micro = [next(batches) for _ in range(args.accum)]
        n = sum(map(len, micro))
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for b in micro:
            z = m.logits([(ids, at) for ids, at, _ in b])
            y = torch.tensor([q.target + [0.0] * (z.shape[1] - len(q.target)) for *_, q in b], device=m.device)
            ty = torch.tensor([TYPES.index(q.type) for *_, q in b], device=m.device)
            loss = decision_loss(z, y / y.sum(-1, keepdim=True), ty).sum() / n
            loss.backward()
            loss_sum += loss.item()
        if not math.isfinite(loss_sum):
            raise RuntimeError(f"loss is {loss_sum} at step {step}")
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()
        step += 1
        run.append(loss_sum)
        if step % 50 == 0:
            left = f"about {(total - step) * (time.time() - t0) / (step - start) / 60:.0f} min left" if total else ""
            print(f"step {step:5d}  loss {np.mean(run):.3f}  {left}", flush=True)
            run = []
        if total and (step % max(1, total // 6) == 0 or step == total):
            v = metrics(m.records(val, args.batch_tokens * 4))
            m.net.train()
            print(f"  held-out rows at {step}: accuracy {v['acc']:.3f}  nll {v['nll']:.3f}  ece {v['ece']:.3f}", flush=True)
            if v["nll"] < best:
                best = v["nll"]
                write(keep(), best_file)
            write({"params": keep(), "opt": opt.state_dict(), "step": step, "total": total, "best": best,
                   "spent": spent + time.time() - t0}, state_file)
    print(f"trained {total} steps in {(spent + time.time() - t0) / 60:.0f} min", flush=True)
    (out / "TRAINED").touch()
    state_file.unlink(missing_ok=True)
    put(torch.load(best_file, map_location="cpu", weights_only=True))


def words(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m = WordModel(args.kind, args.base, args.device)
    print(f"{m.name}: {len(m.names)} one-token labels", flush=True)
    before = out / "before.json"
    if before.exists():
        reps = json.loads(before.read_text())
    else:
        reps = {"untrained": measure(m.records, data, args.per_task, args.calib_per_task)}
        if args.kind == "encoder":
            reps["untrained, yes/no per option"] = measure(m.cloze_records, data, args.per_task, args.calib_per_task)
        before.write_text(json.dumps(reps))
    print("\nBEFORE TRAINING\n" + report(args.kind, reps).split("## Each task")[0], flush=True)
    if args.minutes <= 0:
        return
    train(m, args, out, data)
    reps["trained"] = measure(m.records, data, args.per_task, args.calib_per_task)
    m.temps = reps["trained"]["temperature"]
    m.save(out / "final")
    (out / "report.json").write_text(json.dumps(reps, indent=1))
    text = report(args.kind, reps)
    (out / "final" / "report.md").write_text(text)
    print("\nBEFORE AND AFTER\n" + text, flush=True)
