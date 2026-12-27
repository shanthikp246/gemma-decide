"""Training that starts from the way each stock model already answers, and adds to it.

  embedding  EmbeddingGemma 2. Stock compares the meaning of the state with each option.
             logit = similarity / temperature + gate * (score at the option's new token)
             The gate starts at 0, so step 0 *is* the stock model. A penalty keeps its embeddings
             close to the stock model's.
  encoder    ModernBERT-large. Stock fills in a blank. Every option gets the sentence "Is the
             proposed answer correct, yes or no? Answer: [MASK]"; its logit is yes minus no.
             Nothing is added: training goes through the same words and the same head.
  decoder    Gemma 4 E2B, with Oumi's recipe. A reserved token follows each option; its input and
             output rows start as copies of a letter's, so the model can lean on what it knows
             about answer labels. LoRA over all layers.

The checkpoint is chosen by the average of two losses: rows held out of the training tasks, and
five datasets that are never trained on (devsets.py). Step 0 takes part, so a run that never helps
returns the model it started from.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from . import devsets
from .data import load
from .model import BASE, NEG, DecisionModel, collate, decision_loss, pick_device
from .prompt import LEVEL0, MAX_LEVELS, N_SLOTS, NO, OPT0, TYPES, YES, Encoder, Question, shuffled, state_text
from .stock import by_task, fit, texts_for
from .words import LORA, MAX_TOKENS, WordModel, measure, report, sample, write


class Item:
    """One question ready to run. `size` is (longest sequence, number of sequences)."""

    def __init__(self, q: Question, size, **parts):
        self.q, self.size = q, size
        self.__dict__.update(parts)


class Scorer:
    """What the three models share. A subclass gives item(), logits() and params()."""

    spread = 0.0  # how often a choice question uses random tags instead of the first ones

    def item(self, state, q, rng=None, max_state=None) -> Item: ...

    def logits(self, items) -> torch.Tensor: ...

    def extra_loss(self):
        return 0.0

    def train_mode(self, on: bool): ...

    def batches(self, items, budget):
        """Groups of similar length whose padded size stays under the budget."""
        out, cur, L, n = [], [], 0, 0
        for i in sorted(range(len(items)), key=lambda i: items[i].size):
            l, k = items[i].size
            if cur and (max(L, l) * (n + k) > budget or n + k > 256):
                out.append(cur)
                cur, L, n = [], 0, 0
            cur.append(i)
            L, n = max(L, l), n + k
        return out + ([cur] if cur else [])

    @torch.no_grad()
    def records(self, rows, budget=16384) -> list[dict]:
        self.train_mode(False)
        todo = [(x["task"], self.item(x["state"], q)) for x in rows for q in x["questions"]]
        items = [it for _, it in todo]
        z = [np.zeros(len(it.q.options)) for it in items]
        fits = [i for i, it in enumerate(items) if it.size[0] <= MAX_TOKENS]
        for idx in self.batches([items[i] for i in fits], budget):
            got = self.logits([items[fits[i]] for i in idx]).float().cpu().numpy().astype(np.float64)
            for i, v in zip(idx, got):
                z[fits[i]] = v[: len(z[fits[i]])]
        ok = set(fits)  # a question that does not fit counts as wrong, as in the benchmark
        return [{"task": t, "type": it.q.type, "z": z[i], "y": np.array(it.q.target) if i in ok else np.zeros(len(z[i]))} for i, (t, it) in enumerate(todo)]

    @torch.no_grad()
    def __call__(self, state, questions: dict[str, dict]) -> dict:
        self.train_mode(False)
        out = {}
        for k, r in questions.items():
            q = Question.from_request(r)
            p = (self.logits([self.item(state, q)])[0] / self.temps[q.type]).softmax(-1).tolist()
            out[k] = dict(zip((n for n, _ in q.options), p))
        return out


def stack(rows, fill=NEG):
    n = max(len(r) for r in rows)
    return torch.stack([F.pad(r, (0, n - len(r)), value=fill) for r in rows])


# ---- EmbeddingGemma 2 ---------------------------------------------------------------------------------------
class Hybrid(Scorer):
    kind, spread = "embedding", 0.5

    def __init__(self, base=BASE, device=None, drift=2.0, weights=None):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.name, self.device, self.drift = base, pick_device(device), drift
        cfg = AutoConfig.from_pretrained(base)
        cfg.vision_config = cfg.audio_config = None
        lm = AutoModel.from_pretrained(base, config=cfg, dtype=torch.float32).language_model
        self.tok = AutoTokenizer.from_pretrained(base)
        proj = lm.embedding_projection
        dec = DecisionModel(lm, "tag")
        dec.init_slots(self.tok)
        self.net = nn.ModuleDict({"dec": dec, "proj": proj})
        self.net.register_parameter("gate", nn.Parameter(torch.zeros(len(TYPES))))
        self.net.register_parameter("log_temp", nn.Parameter(torch.full((len(TYPES),), math.log(0.05))))
        self.enc = Encoder(self.tok, dec.vocab_size, MAX_TOKENS)
        self.temps = {t: 1.0 for t in TYPES}
        self.stock = None
        if weights:
            self.net.load_state_dict(load_file(weights))
        self.net.to(self.device).eval()
        self.amp = torch.autocast(self.device.type, torch.bfloat16, enabled=False)

    def start(self, calib_rows, args):
        """Fit the similarity's temperature, put the new scores on a unit scale, keep a stock copy."""
        temps = fit(self.records(calib_rows))
        with torch.no_grad():  # records already divided by exp(log_temp)
            for i, t in enumerate(TYPES):
                self.net["dec"].log_scale[i] = 0.0
                self.net.log_temp[i] += math.log(temps[t])
            items = [self.item(x["state"], x["questions"][0], max_state=1024) for x in calib_rows[:64]]
            for idx in self.batches(items, 8192)[:1]:
                b, ty = self._tag_batch([items[i] for i in idx])
                self.net["dec"].init_scale(b, ty)
        self.net["dec"].backbone.embed_tokens.weight.requires_grad_(False)
        self.stock = copy.deepcopy(nn.ModuleDict({"b": self.net["dec"].backbone, "p": self.net["proj"]})).eval().requires_grad_(False)
        self.amp = torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda")

    def params(self, args):
        body = [p for m in (self.net["dec"].backbone, self.net["proj"]) for p in m.parameters() if p.requires_grad]
        dec = self.net["dec"]
        return [{"params": body, "lr": args.lr}, {"params": [dec.slot_in, dec.tag_q.weight, dec.tag_k.weight, dec.log_scale], "lr": 1e-3, "weight_decay": 0.0},
                {"params": [self.net.gate, self.net.log_temp], "lr": 5e-3, "weight_decay": 0.0}]

    def train_mode(self, on):
        self.net.train(on)
        self.training = on

    training = False

    def item(self, state, q, rng=None, max_state=None):
        order = None
        if rng:
            q, order = shuffled(q, rng, self.spread)
        s = state_text(state)
        if max_state and len(s) > max_state:
            t = self.enc._ids(s)
            if len(t) > max_state:
                s = self.tok.decode(t[:max_state])
        ids, tags = self.enc.question(q, order)
        n = len(self.enc.state(s)) + len(ids)
        packed = self.enc.pack(self.enc.state(s), [q], [order] if order else None) if n <= MAX_TOKENS else None
        text, opts = texts_for(s, q, "state")
        return Item(q, (n, 1), packed=packed, text=text, opts=opts)

    def _tag_batch(self, items):
        b = collate([it.packed for it in items], self.tok.pad_token_id, self.device)
        return b, torch.tensor([TYPES.index(it.q.type) for it in items], device=self.device)

    def _embed(self, ids, backbone, proj, budget=8192):
        """Mean over tokens, projected, unit length: the model card's sentence embedding."""
        out, order, i = [None] * len(ids), sorted(range(len(ids)), key=lambda k: len(ids[k])), 0
        while i < len(order):
            j = i + 1
            while j < len(order) and len(ids[order[j]]) * (j - i + 1) <= budget:
                j += 1
            L = len(ids[order[j - 1]])
            x = torch.tensor([ids[k] + [self.tok.pad_token_id] * (L - len(ids[k])) for k in order[i:j]], device=self.device)
            m = torch.tensor([[1] * len(ids[k]) + [0] * (L - len(ids[k])) for k in order[i:j]], device=self.device)
            with self.amp:
                h = proj(backbone(input_ids=x, attention_mask=m).last_hidden_state).float()
            v = F.normalize((h * m[..., None]).sum(1) / m.sum(1, keepdim=True), dim=-1)
            for k, row in zip(order[i:j], v):
                out[k] = row
            i = j
        return torch.stack(out)

    def logits(self, items):
        texts = list(dict.fromkeys(t for it in items for t in (it.text, *it.opts)))  # labels repeat a lot
        at = {t: i for i, t in enumerate(texts)}
        ids = [i[:MAX_TOKENS] for i in self.tok(texts)["input_ids"]]
        v = self._embed(ids, self.net["dec"].backbone, self.net["proj"])
        if self.training:
            with torch.no_grad():
                v0 = self._embed(ids, self.stock["b"], self.stock["p"])
            self._drift = 1 - (v * v0).sum(-1).mean()
        b, ty = self._tag_batch(items)
        with self.amp:
            tag = self.net["dec"](b, ty)
        sim = stack([v[[at[o] for o in it.opts]] @ v[at[it.text]] for it in items], 0.0)
        ok = b["slots"] >= 0
        z = sim / self.net.log_temp[ty].exp()[:, None] + self.net.gate[ty][:, None] * tag.float().masked_fill(~ok, 0.0)
        return z.masked_fill(~ok, NEG)

    def extra_loss(self):
        return self.drift * self._drift

    def note(self):
        return "gate " + " ".join(f"{t} {g:.2f}" for t, g in zip(TYPES, self.net.gate.tolist()))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}, path / "model.safetensors")
        (path / "decision.json").write_text(json.dumps({"kind": self.kind, "base": self.name, "temperature": self.temps}, indent=2))

    @classmethod
    def restore(cls, path, meta, device):
        return cls(meta["base"], device, weights=Path(path) / "model.safetensors")


# ---- ModernBERT ---------------------------------------------------------------------------------------------
class Cloze(Scorer):
    kind, max_options = "encoder", 6

    def __init__(self, base=None, device=None):
        self.w = WordModel("encoder", base, device)
        self.name, self.net, self.tok, self.device = self.w.name, self.w.net, self.w.tok, self.w.device
        self.yes, self.no = (self.tok(t, add_special_tokens=False)["input_ids"][0] for t in (" yes", " no"))
        self.temps = {t: 1.0 for t in TYPES}

    def start(self, calib_rows, args): ...

    def params(self, args):
        return [{"params": [p for p in self.net.parameters() if p.requires_grad], "lr": args.lr}]

    def train_mode(self, on):
        self.net.train(on)

    def item(self, state, q, rng=None, max_state=None):
        if rng and q.type == "choice" and len(q.options) > self.max_options:
            # In training, every option with probability plus a random few of the others
            keep = [i for i, p in enumerate(q.target) if p > 0][: self.max_options]
            rest = [i for i in range(len(q.options)) if i not in keep]
            idx = keep + rng.sample(rest, max(0, self.max_options - len(keep)))
            t = [q.target[i] for i in idx]
            q = Question("choice", q.instructions, [q.options[i] for i in idx], [x / sum(t) for x in t])
        s = state_text(state)
        if max_state and len(s) > max_state:
            t = self.w._ids(s)
            if len(t) > max_state:
                s = self.tok.decode(t[:max_state])
        if q.type == "noul":
            texts = [f"{s}\n\nQuestion: {q.instructions}\nAnswer (yes or no):"]
        else:
            texts = [f"{s}\n\nQuestion: {q.instructions}\nProposed answer: {n}{': ' + d if d else ''}\nIs the proposed answer correct, yes or no? Answer:" for n, d in q.options]
        seqs = [self.w.head + self.w._ids(t) + self.w.tail for t in texts]
        return Item(q, (max(map(len, seqs)), len(seqs)), seqs=seqs)

    def logits(self, items):
        v = self.w.scores([s for it in items for s in it.seqs])
        v, i, rows = v[:, self.yes] - v[:, self.no], 0, []
        for it in items:
            z = v[i : i + len(it.seqs)]
            rows.append(torch.cat([z, z.new_zeros(1)]) if it.q.type == "noul" else z)
            i += len(it.seqs)
        return stack(rows)

    def note(self):
        return ""

    def save(self, path):
        self.w.temps = self.temps
        self.w.save(path)

    @classmethod
    def restore(cls, path, meta, device):
        return cls(str(path), device)


# ---- Gemma 4 E2B ----------------------------------------------------------------------------------------------
class Oumi(Scorer):
    kind, spread = "decoder", 0.1

    def __init__(self, base=None, device=None, adapter=None):
        self.w = WordModel("decoder", base, device)
        self.name, self.tok, self.device = self.w.name, self.w.tok, self.w.device
        self.core = self.w.net.model  # LoRA is put into these same modules
        self.net, self.V = self.w.net, self.w.net.config.vocab_size
        self.cap = getattr(self.w.net.config, "final_logit_softcapping", None)
        one = lambda text: (lambda t: t[0] if len(t) == 1 else None)(self.tok(text, add_special_tokens=False)["input_ids"])
        # The word each reserved token starts from: yes, no, a digit per level, a label per option
        words = ["answer", "yes", "no", *(str((i + 1) % 10) for i in range(MAX_LEVELS)), *self.w.names]
        assert (YES, NO, LEVEL0, OPT0) == (1, 2, 3, 3 + MAX_LEVELS) and len(words) <= N_SLOTS
        self.max_options = len(self.w.names)
        out_ids = [one(t) or self.tok(t, add_special_tokens=False)["input_ids"][0] for t in words]
        in_ids = [one(" " + t) or o for t, o in zip(words, out_ids)]
        self.like = torch.tensor(in_ids, device=self.device)
        emb, head = self.core.embed_tokens.weight, self.w.net.lm_head.weight
        self.rows = nn.ParameterDict({"tag_in": nn.Parameter(emb[self.like].detach().float().clone()),
                                      "tag_out": nn.Parameter(head[torch.tensor(out_ids, device=self.device)].detach().float().clone())})
        self.temps = {t: 1.0 for t in TYPES}
        if adapter:
            from peft import PeftModel

            self.net = PeftModel.from_pretrained(self.net, str(adapter)).eval()
            with torch.no_grad():
                for k, v in load_file(Path(adapter) / "tags.safetensors").items():
                    self.rows[k].copy_(v)

    def start(self, calib_rows, args):
        from peft import LoraConfig, get_peft_model

        self.net = get_peft_model(self.net, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=LORA, task_type="CAUSAL_LM"))

    def params(self, args):
        return [{"params": [p for p in self.net.parameters() if p.requires_grad], "lr": args.lr},
                {"params": list(self.rows.parameters()), "lr": args.lr, "weight_decay": 0.0}]

    def train_mode(self, on):
        self.net.train(on)

    def item(self, state, q, rng=None, max_state=None):
        order = None
        if rng:
            q, order = shuffled(q, rng, self.spread)
        slots = q.slots()
        if max(slots) >= len(self.like):
            raise ValueError(f"at most {self.max_options} options")
        s = state_text(state)
        if max_state and len(s) > max_state:
            t = self.w._ids(s)
            if len(t) > max_state:
                s = self.tok.decode(t[:max_state])
        ids = self.w.head + self.w._ids(f"{s}\n\nQuestion: {q.instructions}\n")
        for i in order or range(len(slots)):  # the tag comes after its option, so it can see all of it
            n, d = q.options[i]
            ids = ids + self.w._ids(f"{n}: {d}" if d else n) + [self.V + slots[i]] + self.w._ids("\n")
        # The reply position of the chat format is the readout: it is where the model gives its answer
        ids = ids + self.w._ids("\nReply with only the tag of the best answer.") + self.w.tail
        return Item(q, (len(ids), 1), ids=ids, slots=slots)

    def logits(self, items):
        L = max(len(it.ids) for it in items)
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(it.ids)) + it.ids for it in items], device=self.device)
        mask = torch.tensor([[0] * (L - len(it.ids)) + [1] * len(it.ids) for it in items], device=self.device)
        ours = ids >= self.V
        r = (ids - self.V).clamp_min(0)
        plain = torch.where(ours, self.like[r], ids)
        emb = self.core.embed_tokens
        x = emb(plain)
        x = torch.where(ours[..., None], (self.rows["tag_in"][r] * emb.embed_scale).to(x.dtype), x)
        per_layer = self.core.get_per_layer_inputs(plain, None) if self.core.hidden_size_per_layer_input else None
        with self.w.amp:
            h = self.core(inputs_embeds=x, per_layer_inputs=per_layer, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                          use_cache=False, logits_to_keep=1).last_hidden_state[:, -1]
        h = h.float()
        rows = []
        for i, it in enumerate(items):
            z = self.rows["tag_out"][torch.tensor(it.slots, device=self.device)] @ h[i]
            rows.append(self.cap * torch.tanh(z / self.cap) if self.cap else z)
        return stack(rows)

    def note(self):
        return ""

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.net.save_pretrained(path)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.rows.items()}, path / "tags.safetensors")
        (path / "decision.json").write_text(json.dumps({"kind": self.kind, "base": self.name, "temperature": self.temps}, indent=2))

    @classmethod
    def restore(cls, path, meta, device):
        return cls(meta["base"], device, adapter=path)


KINDS = {"embedding": Hybrid, "encoder": Cloze, "decoder": Oumi}


def load_model(path, device=None):
    """A folder or a Hugging Face repo id."""
    if not Path(path).exists():
        from huggingface_hub import snapshot_download

        path = snapshot_download(str(path))
    meta = json.loads((Path(path) / "decision.json").read_text())
    m = KINDS[meta["kind"]].restore(path, meta, device)
    m.temps = meta["temperature"]
    return m


# ---- training ---------------------------------------------------------------------------------------------------
def pick_score(m, val, dev, budget):
    """Average loss on held-out rows of the training tasks and on datasets never trained on."""
    recs = m.records(val, budget)
    temps = fit(recs)
    a, b = by_task(recs, temps), by_task(m.records(dev, budget), temps)
    mean = lambda d, k: float(np.mean([v[k] for v in d.values()]))
    return {"score": (mean(a, "nll") + mean(b, "nll")) / 2, "trained_nll": mean(a, "nll"), "trained_acc": mean(a, "acc"), "new_nll": mean(b, "nll"), "new_acc": mean(b, "acc")}


def train(m: Scorer, args, out: Path, data: Path, dev):
    torch.manual_seed(0)
    rng = random.Random(0)
    val = sample(load(data / "calib.jsonl"), args.val_per_task, seed=1)
    m.start(sample(load(data / "calib.jsonl"), args.calib_per_task), args)
    groups = m.params(args)
    params = [p for g in groups for p in g["params"]]
    base_lr = [g["lr"] for g in groups]
    best_file, state_file, done = out / "best.pt", out / "trainer.pt", out / "TRAINED"

    @torch.no_grad()
    def put(ts):
        for p, t in zip(params, ts, strict=True):
            p.copy_(t)

    keep = lambda: [p.detach().cpu().clone() for p in params]
    if done.exists():
        put(torch.load(best_file, map_location="cpu", weights_only=True))
        return json.loads(done.read_text())
    opt = torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.98))
    step, total, spent, log = 0, None, 0.0, []
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=True)
        put(st["params"])
        opt.load_state_dict(st["opt"])
        step, total, spent, log = st["step"], st["total"], st["spent"], st["log"]
        rng.seed(step)
        print(f"resumed at step {step} of {total}", flush=True)

    def check():
        v = {"step": step, **pick_score(m, val, dev, args.batch_tokens * 4)}
        better = not log or v["score"] < min(x["score"] for x in log)
        log.append(v)
        print(f"  step {step}: new datasets {v['new_acc']:.3f} (loss {v['new_nll']:.3f}), trained tasks {v['trained_acc']:.3f} (loss {v['trained_nll']:.3f})"
              f"  {m.note()}{'  <- best so far' if better else ''}", flush=True)
        if better:
            write(keep(), best_file)
        m.train_mode(True)

    print(f"{m.device} | {sum(p.numel() for p in params) / 1e6:.1f}M trainable", flush=True)
    if not log:
        check()

    rows = defaultdict(list)
    for x in load(data / "train.jsonl"):
        rows[x["task"]].append(x)
    tasks = sorted(rows)
    w = [math.sqrt(len(rows[t])) for t in tasks]

    def stream():
        while True:
            pool = []
            for t in rng.choices(tasks, w, k=256):
                x = rng.choice(rows[t])
                pool.append(m.item(x["state"], rng.choice(x["questions"]), rng, args.max_state))
            pool = [it for it in pool if it.size[0] <= MAX_TOKENS]
            groups = [[pool[i] for i in idx] for idx in m.batches(pool, args.batch_tokens)]
            rng.shuffle(groups)
            yield from groups

    def lr_at(s):
        if total is None:
            return min(1.0, (s + 1) / 100)
        warm = max(1, min(100, total // 10))
        return min((s + 1) / warm, 0.05 + 0.475 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total - warm)))))

    m.train_mode(True)
    it, t0, first, run, probe, t5 = stream(), time.time(), step, [], min(40, args.steps), None
    while total is None or step < total:
        if step - first == 10 and t5 is None:
            t5 = time.time()
        if total is None and step >= probe:
            each = (time.time() - t5) / (step - first - 10) if t5 and step - first > 10 else 0
            total = max(step + 1, min(args.steps, int(args.minutes * 60 / each))) if each else args.steps
            print(f"{each:.2f} s per step, so {total} steps", flush=True)
        for g, lr in zip(opt.param_groups, base_lr):
            g["lr"] = lr * lr_at(step)
        micro = [next(it) for _ in range(args.accum)]
        n = sum(map(len, micro))
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for b in micro:
            z = m.logits(b)
            y = torch.tensor([x.q.target + [0.0] * (z.shape[1] - len(x.q.target)) for x in b], device=m.device)
            ty = torch.tensor([TYPES.index(x.q.type) for x in b], device=m.device)
            loss = decision_loss(z, y / y.sum(-1, keepdim=True), ty).sum() / n
            (loss + m.extra_loss() * len(b) / n).backward()
            tot += loss.item()
        if not math.isfinite(tot):
            raise RuntimeError(f"loss is {tot} at step {step}")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        run.append(tot)
        if step % 50 == 0:
            left = f"about {(total - step) * (time.time() - t0) / (step - first) / 60:.0f} min left" if total else ""
            print(f"step {step:5d}  loss {np.mean(run):.3f}  {left}  {m.note()}", flush=True)
            run = []
        if total and (step % max(1, total // args.checks) == 0 or step == total):
            check()
            write({"params": keep(), "opt": opt.state_dict(), "step": step, "total": total, "spent": spent + time.time() - t0, "log": log}, state_file)
    done.write_text(json.dumps(log))
    state_file.unlink(missing_ok=True)
    put(torch.load(best_file, map_location="cpu", weights_only=True))
    return log


def aligned(args):
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (data / "dev.jsonl").exists():
        devsets.build(data / "dev.jsonl")
    dev = load(data / "dev.jsonl")
    train_keys = {str(json.loads(l)["state"]).lower().strip() for l in open(data / "train.jsonl")}
    dev = [x for x in dev if str(x["state"]).lower().strip() not in train_keys]
    m = KINDS[args.kind](args.base, args.device) if args.base else KINDS[args.kind](device=args.device)
    size = dict(data=data, per_task=args.per_task, calib_per_task=args.calib_per_task)
    before = out / "before.json"
    if before.exists():
        reps = json.loads(before.read_text())
    else:
        if args.kind == "decoder":  # stock is asked for a letter; the recipe's own format is shown next to it
            reps = {"stock": measure(m.w.records, **size), "recipe before training": measure(m.records, **size)}
        else:
            reps = {"stock": measure(m.records, **size)}
        before.write_text(json.dumps(reps))
    print("\nBEFORE TRAINING\n" + report(args.kind, reps).split("## Each task")[0], flush=True)
    log = train(m, args, out, data, dev)
    best = min(log, key=lambda x: x["score"])
    print(f"kept the checkpoint of step {best['step']} (of {log[-1]['step']})", flush=True)
    m.amp = torch.autocast(m.device.type, torch.bfloat16, enabled=False) if args.kind == "embedding" else getattr(m, "amp", None)
    reps["trained"] = measure(m.records, **size)
    m.temps = reps["trained"]["temperature"]
    m.save(out / "final")
    (out / "report.json").write_text(json.dumps({"reports": reps, "checks": log}, indent=1))
    text = report(args.kind, reps) + f"\nCheckpoint: step {best['step']} of {log[-1]['step']}, chosen on held-out rows and five datasets never trained on.\n"
    (out / "final" / "report.md").write_text(text)
    print("\nBEFORE AND AFTER\n" + text, flush=True)
