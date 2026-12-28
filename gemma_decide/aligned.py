"""Training that starts from the way each stock model already answers, and adds to it.

  embedding  EmbeddingGemma 2. Stock compares the meaning of the state with each option.
             logit = similarity / temperature + score at the option's new token
             The new score is a product with a matrix that starts at zero, so step 0 *is* the stock
             model and the score learns from the first step. (A gate at zero in front of a random
             score did not work: neither could learn before the other.) A penalty keeps the
             embeddings close to the stock model's.
  encoder    ModernBERT-large. Stock fills in blanks. Every option is followed by its own blank,
             "Right answer, yes or no? [MASK]", and its logit is yes minus no there. All options of
             all questions share one sequence. Nothing is added: same words, same head.
  cloze      The same model asked about one option at a time. It needs a pass per option, so it is
             kept only as a stronger way to score the stock model.
  decoder    Gemma 4 E2B. Stock lists the options as A, B, C and picks a letter as its next word.
             That stays as it is, and a LoRA adapter over all layers starts at zero, so step 0 is
             the stock model. Where stock was already right, a penalty keeps its answer.
  oumi       Gemma 4 E2B with Oumi's recipe, kept for comparison. A reserved token follows each
             option; its rows start as copies of a letter's. This changes the prompt, and before
             any training it scored below stock (0.563 against 0.654 on JevBench).

Serving: `model(state, questions)` answers every question in one forward pass. The state is read once
and each question is a branch that sees the state and itself (Oumi's tree batching).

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
from .model import BASE, NEG, DecisionModel, collate, decision_loss, pick_device, tree_masks
from .prompt import LEVEL0, MAX_LEVELS, N_SLOTS, NO, OPT0, TYPES, YES, Encoder, Question, shuffled, state_text
from .stock import by_task, fit, texts_for
from .words import LORA, MAX_TOKENS, WordModel, measure, report, sample, write


class Item:
    """One question ready to run. `size` is (longest sequence, number of sequences)."""

    def __init__(self, q: Question, size, **parts):
        self.q, self.size = q, size
        self.__dict__.update(parts)


def fewer_options(q: Question, rng, limit: int) -> Question:
    """Every option that carries probability, plus a random few of the others, in their old order."""
    if q.type != "choice" or len(q.options) <= limit:
        return q
    keep = [i for i, p in enumerate(q.target) if p > 0][:limit]
    rest = [i for i in range(len(q.options)) if i not in keep]
    idx = sorted(keep + rng.sample(rest, limit - len(keep)))
    t = [q.target[i] for i in idx]
    return Question("choice", q.instructions, [q.options[i] for i in idx], [x / sum(t) for x in t])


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

    def together(self, state, qs) -> list[torch.Tensor]:
        """Logits of every question from one forward pass."""
        return [self.logits([self.item(state, q)])[0] for q in qs]

    @torch.no_grad()
    def __call__(self, state, questions: dict[str, dict]) -> dict:
        self.train_mode(False)
        qs = {k: Question.from_request(r) for k, r in questions.items()}
        out = {}
        for (k, q), z in zip(qs.items(), self.together(state, list(qs.values()))):
            p = (z[: len(q.options)].float() / self.temps[q.type]).softmax(-1).tolist()
            out[k] = dict(zip((n for n, _ in q.options), p))
        return out


def causal_tree_masks(branch, pos, window):
    """As tree_masks, for a left-to-right network: a token sees earlier tokens of the state and of
    its own branch. Shapes (1, 1, L, L); True means "may attend"."""
    q, k, d = branch[:, :, None], branch[:, None, :], pos[:, :, None] - pos[:, None, :]
    full = ((k == 0) | (k == q)) & (d >= 0)
    return {"full_attention": full[:, None], "sliding_attention": (full & (d < window))[:, None]}


def stack(rows, fill=NEG):
    n = max(len(r) for r in rows)
    return torch.stack([F.pad(r, (0, n - len(r)), value=fill) for r in rows])


# ---- EmbeddingGemma 2 ---------------------------------------------------------------------------------------
class Hybrid(Scorer):
    kind, spread, checkpointing = "embedding", 0.5, True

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
        self.net.register_parameter("log_temp", nn.Parameter(torch.full((len(TYPES),), math.log(0.05))))
        # Always 1 now. The first published model was trained with this as a gate that stayed near 0
        self.net.register_buffer("gate", torch.ones(len(TYPES)))
        self.enc = Encoder(self.tok, dec.vocab_size, MAX_TOKENS)
        self.temps = {t: 1.0 for t in TYPES}
        self.stock = None
        if weights:
            self.net.load_state_dict(load_file(weights))
        self.new_score, self._share = bool(weights), 0.0  # an untrained model has no second score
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
            self.net["dec"].tag_q.weight.zero_()
        self.new_score = True
        self.net["dec"].backbone.embed_tokens.weight.requires_grad_(False)
        self.stock = copy.deepcopy(nn.ModuleDict({"b": self.net["dec"].backbone, "p": self.net["proj"]})).eval().requires_grad_(False)
        if self.checkpointing:  # two passes per step: recompute activations instead of keeping them
            self.net["dec"].backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.amp = torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda")

    def params(self, args):
        body = [p for m in (self.net["dec"].backbone, self.net["proj"]) for p in m.parameters() if p.requires_grad]
        dec = self.net["dec"]
        return [{"params": body, "lr": args.lr}, {"params": [dec.slot_in, dec.tag_q.weight, dec.tag_k.weight, dec.log_scale], "lr": 1e-3, "weight_decay": 0.0},
                {"params": [self.net.log_temp], "lr": 5e-3, "weight_decay": 0.0}]

    def train_mode(self, on):
        self.net.train(on)
        self.training = on

    training = False

    def item(self, state, q, rng=None, max_state=None):
        order = None
        if rng:
            # Each option is also embedded on its own, so long lists are costly. Most get 8 options
            # and some keep up to 128; random tags make sure all 255 still get trained
            q, order = shuffled(fewer_options(q, rng, 128 if rng.random() < 0.1 else 8), rng, self.spread)
        s = state_text(state)
        if max_state and len(s) > max_state:
            t = self.enc._ids(s)
            if len(t) > max_state:
                s = self.tok.decode(t[:max_state])
        ids, tags = self.enc.question(q, order)
        n = len(self.enc.state(s)) + len(ids)
        packed = self.enc.pack(self.enc.state(s), [q], [order] if order else None) if n <= MAX_TOKENS else None
        text, opts = texts_for(s, q, "state")
        return Item(q, (n, 1), packed=packed, text=text, opts=opts, lengths={t: len(self.enc._ids(t)) + 2 for t in (text, *opts)} if rng else None)

    def cost(self, items):
        """Tokens in one forward pass: the padded sequences plus every text that gets embedded."""
        n = sorted({t: k for it in items for t, k in it.lengths.items()}.values())
        cuts = self._cuts(n, 8192)
        padded = sum(n[j - 1] * (j - i) for i, j in zip([0, *cuts], cuts))
        return max(it.size[0] for it in items) * len(items) + padded

    def batches(self, items, budget):
        if not self.training:
            return super().batches(items, budget)
        out, cur = [], []  # with gradients, the embedded texts take memory too
        for i in sorted(range(len(items)), key=lambda i: items[i].size):
            if cur and self.cost([items[k] for k in (*cur, i)]) > 2 * budget:
                out.append(cur)
                cur = []
            cur.append(i)
        return out + ([cur] if cur else [])

    def _tag_batch(self, items):
        b = collate([it.packed for it in items], self.tok.pad_token_id, self.device)
        return b, torch.tensor([TYPES.index(it.q.type) for it in items], device=self.device)

    @staticmethod
    def _cuts(lengths, budget):
        """Where to split a sorted list of lengths into padded groups. A short label must not be
        padded to the length of a long state, so a group's longest is at most 1.5 times its shortest."""
        i, cuts = 0, []
        for j in range(1, len(lengths) + 1):
            if j == len(lengths) or lengths[j] * (j - i + 1) > budget or lengths[j] > 1.5 * lengths[i] + 8:
                cuts.append(j)
                i = j
        return cuts

    def _embed(self, ids, backbone, proj, budget=8192):
        """Mean over tokens, projected, unit length: the model card's sentence embedding."""
        out = [None] * len(ids)
        order = sorted(range(len(ids)), key=lambda k: len(ids[k]))
        i = 0
        for j in self._cuts([len(ids[k]) for k in order], budget):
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
        tag = tag.float().masked_fill(~ok, 0.0) * self.net.gate[ty][:, None] * self.new_score
        z = sim / self.net.log_temp[ty].exp()[:, None] + tag
        if self.training:  # how much the new score separates the options, next to the similarity
            spread = lambda x: float(torch.stack([row[k].std(unbiased=False) for row, k in zip(x.detach(), ok)]).mean())
            self._share = 0.95 * self._share + 0.05 * spread(tag) / max(spread(sim / self.net.log_temp[ty].exp()[:, None]), 1e-6)
        return z.masked_fill(~ok, NEG)

    def together(self, state, qs):
        """One sequence holds the state on its own, every distinct option on its own, and the state
        with all questions behind it. Each part only sees itself, at its own positions."""
        items = [self.item(state, q) for q in qs]
        texts = list(dict.fromkeys(t for it in items for t in (it.text, *it.opts)))
        parts = [i[:MAX_TOKENS] for i in self.tok(texts)["input_ids"]]
        tree = self.enc.pack(self.enc.state(state_text(state)), qs)
        ids, pos, part, branch = [], [], [], []
        for n, x in enumerate(parts):
            ids, pos, part, branch = ids + x, pos + list(range(len(x))), part + [n] * len(x), branch + [0] * len(x)
        base = len(ids)
        ids, pos, part, branch = ids + tree.input_ids, pos + tree.position_ids, part + [len(parts)] * len(tree.input_ids), branch + tree.branch_ids
        ids, pos, part, branch = (torch.tensor([x], device=self.device) for x in (ids, pos, part, branch))
        full = (part[:, :, None] == part[:, None, :]) & ((branch[:, None, :] == 0) | (branch[:, None, :] == branch[:, :, None]))
        dec = self.net["dec"]
        near = (pos[:, :, None] - pos[:, None, :]).abs() <= dec.config.sliding_window
        h = dec.backbone(inputs_embeds=dec.embed(ids), position_ids=pos, attention_mask={"full_attention": full[:, None], "sliding_attention": (full & near)[:, None]}).last_hidden_state[0]
        v, i = [], 0
        for x in parts:
            v.append(F.normalize(self.net["proj"](h[i : i + len(x)]).float().mean(0), dim=-1))
            i += len(x)
        at, out = {t: k for k, t in enumerate(texts)}, []
        for n, (it, q) in enumerate(zip(items, qs)):
            t = TYPES.index(q.type)
            sim = torch.stack([v[at[o]] for o in it.opts]) @ v[at[it.text]]
            tags = h[torch.tensor([base + k for k in tree.tags[n]], device=self.device)].float()
            tag = dec.tag_k(tags) @ dec.tag_q(h[base + tree.readouts[n]].float()) * dec.log_scale[t].exp()
            out.append(sim / self.net.log_temp[t].exp() + self.net.gate[t] * tag * self.new_score)
        return out

    def extra_loss(self):
        return self.drift * self._drift

    def note(self):
        return f"new score / similarity {self._share:.2f}"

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
    kind, max_options = "cloze", 6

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
        if rng:
            q = fewer_options(q, rng, self.max_options)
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
        meta = {"kind": self.kind, "base": self.name, "temperature": self.temps, "one_pass": isinstance(self, Blanks)}
        (Path(path) / "decision.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def restore(cls, path, meta, device):
        return cls(str(path), device)


class Blanks(Cloze):
    """One blank after every option, so one pass answers everything. The state does not see the
    questions, which is what lets several of them share it without changing each other's answers."""

    kind, max_options, spread = "encoder", 32, 0.0

    def branch(self, q, order=None):
        """Token ids of one question, and where the blank of each option is (in option order)."""
        ids, at = self.w._ids(f"Question: {q.instructions}\n"), [0] * len(q.options)
        if q.type == "noul":
            ids = ids + self.w._ids("Answer, yes or no?")
            return ids + self.w.tail, [len(ids)]
        for i in order or range(len(q.options)):
            n, d = q.options[i]
            ids = ids + self.w._ids(f"Option: {n}{': ' + d if d else ''}. Right answer, yes or no?")
            at[i] = len(ids)
            ids = ids + [self.tok.mask_token_id] + self.w._ids("\n")
        return ids + [self.tok.sep_token_id], at

    def state(self, state, max_state=None):
        ids = self.w._ids(state_text(state) + "\n\n")
        return self.w.head + (ids[:max_state] if max_state else ids)

    def item(self, state, q, rng=None, max_state=None):
        order = None
        if rng:
            q, order = shuffled(fewer_options(q, rng, 255 if rng.random() < 0.1 else self.max_options), rng)
        s, (b, at) = self.state(state, max_state), self.branch(q, order)
        return Item(q, (len(s) + len(b), 1), seq=[(s, [b])], at=[[len(s) + i for i in at]])

    def _hidden(self, seqs):
        """seqs: (state ids, [branch ids, ...]) per sequence."""
        L = max(len(s) + sum(map(len, b)) for s, b in seqs)
        ids, pos, br = [], [], []
        for s, bs in seqs:
            x, p, k = list(s), list(range(len(s))), [0] * len(s)
            for n, b in enumerate(bs, start=1):
                x, p, k = x + b, p + list(range(len(s), len(s) + len(b))), k + [n] * len(b)
            fill = L - len(x)
            ids, pos, br = ids + [x + [self.tok.pad_token_id] * fill], pos + [p + [0] * fill], br + [k + [-1] * fill]
        ids, pos, br = (torch.tensor(x, device=self.device) for x in (ids, pos, br))
        masks = tree_masks(br, pos, self.net.config.sliding_window)
        return self.net.model(input_ids=ids, position_ids=pos, attention_mask=masks).last_hidden_state

    def _read(self, h, at, noul):
        with self.w.amp:
            v = self.net.decoder(self.net.head(h[torch.tensor(at, device=self.device)])).float()
        z = v[:, self.yes] - v[:, self.no]
        return torch.cat([z, z.new_zeros(1)]) if noul else z

    def logits(self, items):
        with self.w.amp:
            h = self._hidden([it.seq[0] for it in items])
        return stack([self._read(h[i], it.at[0], it.q.type == "noul") for i, it in enumerate(items)])

    def together(self, state, qs):
        s, bs = self.state(state), [self.branch(q) for q in qs]
        with self.w.amp:
            h = self._hidden([(s, [b for b, _ in bs])])[0]
        out, i = [], len(s)
        for q, (b, at) in zip(qs, bs):
            out.append(self._read(h, [i + k for k in at], q.type == "noul"))
            i += len(b)
        return out


# ---- Gemma 4 E2B ----------------------------------------------------------------------------------------------
class Letters(Scorer):
    kind = "decoder"

    def __init__(self, base=None, device=None, adapter=None, keep=0.5):
        self.w = WordModel("decoder", base, device, adapter=adapter)
        self.name, self.tok, self.device, self.keep = self.w.name, self.w.tok, self.w.device, keep
        self.temps = {t: 1.0 for t in TYPES}
        self.stock_temps = dict(self.temps)

    @property
    def net(self):
        return self.w.net

    def start(self, calib_rows, args):
        from peft import LoraConfig, get_peft_model

        self.stock_temps = fit(self.records(calib_rows))
        self.w.net = get_peft_model(self.w.net, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=LORA, task_type="CAUSAL_LM"))

    def params(self, args):
        return [{"params": [p for p in self.net.parameters() if p.requires_grad], "lr": args.lr}]

    training = False

    def train_mode(self, on):
        self.net.train(on)
        self.training = on

    def item(self, state, q, rng=None, max_state=None):
        order = None
        if rng:
            order = list(range(len(q.options)))
            if q.type == "score":  # scales usually arrive in order; the target follows its level
                r = rng.random()
                order = order[::-1] if r < 0.3 else rng.sample(order, len(order)) if r < 0.5 else order
            else:
                rng.shuffle(order)
        ids, at = self.w.encode(state, q, order, max_state)
        return Item(q, (len(ids), 1), pair=(ids, at))

    def logits(self, items):
        pairs = [it.pair for it in items]
        z = self.w.logits(pairs)
        if self.training:
            with torch.no_grad(), self.net.disable_adapter():
                z0 = self.w.logits(pairs)
            T = torch.tensor([[self.stock_temps[it.q.type]] for it in items], device=self.device)
            right = torch.tensor([it.q.target[int(k)] == max(it.q.target) for it, k in zip(items, z0.argmax(-1))], device=self.device)
            p0 = (z0 / T).softmax(-1)
            kl = (p0 * ((z0 / T).log_softmax(-1) - z.log_softmax(-1))).sum(-1)
            self._kept = (kl * right).mean()
        return z

    def together(self, state, qs):
        """The questions' sequences share a beginning (the state). It is read once; the rest of each
        becomes a branch, at the positions it would have on its own."""
        pairs = [self.w.encode(state, q) for q in qs]
        first, n = pairs[0][0], min(len(ids) for ids, _ in pairs) - 1
        shared = next((i for i in range(n) if any(ids[i] != first[i] for ids, _ in pairs)), n)
        x, pos, br, ends = list(first[:shared]), list(range(shared)), [0] * shared, []
        for k, (ids, _) in enumerate(pairs, start=1):
            x, pos, br = x + ids[shared:], pos + list(range(shared, len(ids))), br + [k] * (len(ids) - shared)
            ends.append(len(x) - 1)
        x, pos, br = (torch.tensor([v], device=self.device) for v in (x, pos, br))
        net = self.net.base_model.model if hasattr(self.net, "peft_config") else self.net  # LoRA sits inside these modules
        with self.w.amp:
            h = net.model(input_ids=x, position_ids=pos, use_cache=False,
                          attention_mask=causal_tree_masks(br, pos, net.config.sliding_window)).last_hidden_state[0, ends]
            z = net.lm_head(h).float()
        cap = getattr(net.config, "final_logit_softcapping", None)
        z = (cap * torch.tanh(z / cap) if cap else z)[:, self.w.labels]
        return [z[i, torch.tensor(at, device=self.device)] for i, (_, at) in enumerate(pairs)]

    def extra_loss(self):
        return self.keep * self._kept

    def note(self):
        return ""

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.net.save_pretrained(path)
        (path / "decision.json").write_text(json.dumps({"kind": self.kind, "base": self.name, "temperature": self.temps}, indent=2))

    @classmethod
    def restore(cls, path, meta, device):
        return cls(meta["base"], device, adapter=path)


class Oumi(Scorer):
    kind, spread = "oumi", 0.1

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


KINDS = {"embedding": Hybrid, "encoder": Blanks, "cloze": Cloze, "decoder": Letters, "oumi": Oumi}


def load_model(path, device=None):
    """A folder or a Hugging Face repo id."""
    if not Path(path).exists():
        from huggingface_hub import snapshot_download

        path = snapshot_download(str(path))
    meta = json.loads((Path(path) / "decision.json").read_text())
    kind = "oumi" if (Path(path) / "tags.safetensors").exists() else meta["kind"]
    if kind == "encoder" and not meta.get("one_pass"):  # published before the one-pass version
        kind = "cloze"
    m = KINDS[kind].restore(path, meta, device)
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
        if args.kind == "oumi":  # stock is asked for a letter; the recipe's own format is shown next to it
            reps = {"stock": measure(m.w.records, **size), "recipe before training": measure(m.records, **size)}
        elif args.kind == "encoder":  # asked one option at a time, stock may do better: that is the bar
            one = Cloze.__new__(Cloze)
            one.__dict__.update(m.__dict__)
            reps = {"stock": measure(one.records, **size), "one pass before training": measure(m.records, **size)}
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
