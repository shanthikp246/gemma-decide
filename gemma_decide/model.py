"""EmbeddingGemma 2 with a decision readout.

What differs from the causal-LLM version of the recipe:
  * The backbone is a bidirectional encoder. A branch is bidirectional inside itself and sees the
    whole state, but the state never sees a question. That keeps tree packing exact, and it is the
    mask used in training as well as serving.
  * There is no output head to reuse, so one has to be learned. Two are provided:
      tag   compare the readout token's state with the state at each option's tag. An encoder
            already has a finished summary of every option there, so there is little to learn.
      slot  the recipe as written: one output row per reserved token, started from the input
            embedding of the matching word ("A", "yes", "3"). The model must learn to carry
            each option's slot identity over to the readout token, which takes more training.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .prompt import LEVEL0, MAX_LEVELS, MAX_OPTIONS, N_SLOTS, NO, OPT0, READOUT, TYPES, YES, Packed

BASE = "google/embeddinggemma-2"
NEG = -1e9


def tree_masks(branch: torch.Tensor, pos: torch.Tensor, window: int) -> dict[str, torch.Tensor]:
    """branch: (B, L), 0 = state, i > 0 = question i, -1 = padding. True means "may attend"."""
    q, k = branch[:, :, None], branch[:, None, :]
    full = (k == 0) | (k == q)
    full = full & (q >= 0) & (k >= 0)
    # Padding attends to itself only: a fully masked row would turn into NaN in softmax
    full = full | torch.eye(branch.shape[1], dtype=torch.bool, device=branch.device)
    # Distance is measured in position ids, not in packed index
    near = (pos[:, :, None] - pos[:, None, :]).abs() <= window
    return {"full_attention": full[:, None], "sliding_attention": (full & near)[:, None]}


def collate(packed: list[Packed], pad_id: int, device="cpu") -> dict:
    L = max(len(p.input_ids) for p in packed)
    n_opt = max(len(s) for p in packed for s in p.slots)

    def pad(xs, v):
        return torch.tensor([x + [v] * (L - len(x)) for x in xs], device=device)

    rows, readouts, slots, tags = [], [], [], []
    for b, p in enumerate(packed):
        for r, s, t in zip(p.readouts, p.slots, p.tags):
            rows.append(b)
            readouts.append(r)
            slots.append(s + [-1] * (n_opt - len(s)))
            tags.append(t + [0] * (n_opt - len(t)))
    return {
        "input_ids": pad([p.input_ids for p in packed], pad_id),
        "position_ids": pad([p.position_ids for p in packed], 0),
        "branch_ids": pad([p.branch_ids for p in packed], -1),
        "rows": torch.tensor(rows, device=device),
        "readouts": torch.tensor(readouts, device=device),
        "slots": torch.tensor(slots, device=device),
        "tags": torch.tensor(tags, device=device),
    }


class DecisionModel(nn.Module):
    def __init__(self, backbone, readout: str = "tag"):
        super().__init__()
        if readout not in ("slot", "tag"):
            raise ValueError("readout must be 'slot' or 'tag'")
        self.backbone = backbone
        self.config = backbone.config
        self.readout = readout
        self.vocab_size = self.config.vocab_size
        d = self.config.hidden_size
        # Read the 512-d hidden state, which shares its width with the token embeddings, rather
        # than the 768-d sentence-embedding projection.
        self.backbone.embedding_projection = nn.Identity()
        self.slot_in = nn.Parameter(torch.zeros(N_SLOTS, d))
        if readout == "slot":
            self.slot_out = nn.Parameter(torch.zeros(N_SLOTS, d))
        else:
            self.tag_q = nn.Linear(d, d, bias=False)
            self.tag_k = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.tag_q.weight)
            nn.init.eye_(self.tag_k.weight)
        # One scale per question type, since each type drifts by its own amount
        self.log_scale = nn.Parameter(torch.zeros(len(TYPES)))

    # ---- construction -------------------------------------------------------------------------
    @classmethod
    def from_base(cls, name: str = BASE, readout: str = "tag"):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        cfg = AutoConfig.from_pretrained(name)
        cfg.vision_config = None  # text only: skips the 170M vision and 300M audio encoders
        cfg.audio_config = None
        full, info = AutoModel.from_pretrained(
            name, config=cfg, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True
        )
        if info["missing_keys"]:
            raise RuntimeError(f"weights missing from {name}: {sorted(info['missing_keys'])[:5]}")
        tok = AutoTokenizer.from_pretrained(name)
        model = cls(full.language_model, readout)
        model.init_slots(tok)
        return model, tok

    @torch.no_grad()
    def init_slots(self, tok, noise: float = 0.1, seed: int = 0):
        emb = self.backbone.embed_tokens.weight
        g = torch.Generator().manual_seed(seed)

        def row(text):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            return emb[ids].mean(0)

        def jitter(v, amount):
            n = torch.randn(v.shape, generator=g).to(v)
            return v + amount * v.norm() * n / n.norm()

        letters = [row(chr(65 + i)) for i in range(26)]
        rows = torch.zeros_like(self.slot_in)
        rows[READOUT] = row("answer")
        rows[YES], rows[NO] = row("yes"), row("no")
        for i in range(MAX_LEVELS):
            rows[LEVEL0 + i] = row(str(i + 1))
        for i in range(MAX_OPTIONS):
            # A..Z, then blends of two letters (AA, AB, ...) with more noise to keep them apart
            if i < 26:
                rows[OPT0 + i] = jitter(letters[i], noise)
            else:
                hi, lo = divmod(i - 26, 26)
                rows[OPT0 + i] = jitter((letters[hi] + letters[lo]) / 2, 5 * noise)
        self.slot_in.copy_(rows)
        if self.readout == "slot":
            self.slot_out.copy_(rows)

    @torch.no_grad()
    def init_scale(self, batch: dict, qtypes: torch.Tensor):
        """An encoder's final hidden states were never fitted to these rows, so raw logits can be
        far too large or small. Start each question type with logits of unit spread."""
        logits = self(batch, qtypes)
        valid = batch["slots"] >= 0
        stds = [logits[i][valid[i]].std(unbiased=False) for i in range(len(logits))]
        overall = torch.stack(stds).mean()
        for t in range(len(TYPES)):
            mine = [s for s, q in zip(stds, qtypes.tolist()) if q == t]
            s = torch.stack(mine).mean() if mine else overall
            self.log_scale[t] -= s.clamp_min(1e-6).log().float()

    # ---- forward --------------------------------------------------------------------------------
    def embed(self, ids):
        special = ids >= self.vocab_size
        emb = self.backbone.embed_tokens
        x = emb(ids.masked_fill(special, 0))
        own = self.slot_in[(ids - self.vocab_size).clamp_min(0)] * emb.scalar_embed_scale
        return torch.where(special[..., None], own.to(x.dtype), x)

    def forward(self, batch: dict, qtypes: torch.Tensor) -> torch.Tensor:
        """Returns (n_questions, max_options) logits; slots that do not exist hold a large negative."""
        x = self.embed(batch["input_ids"])
        masks = tree_masks(batch["branch_ids"], batch["position_ids"], self.config.sliding_window)
        h = self.backbone(inputs_embeds=x, position_ids=batch["position_ids"], attention_mask=masks).last_hidden_state
        rows = batch["rows"]
        r = h[rows, batch["readouts"]].float()

        slots, valid = batch["slots"].clamp_min(0), batch["slots"] >= 0
        if self.readout == "slot":
            logits = torch.einsum("nd,nkd->nk", r, self.slot_out[slots].float())
        else:
            t = h[rows[:, None], batch["tags"]].float()
            logits = torch.einsum("nd,nkd->nk", self.tag_q(r), self.tag_k(t))
        logits = logits * self.log_scale[qtypes].exp()[:, None]
        return logits.masked_fill(~valid, NEG)

    # ---- save / load ----------------------------------------------------------------------------
    def save(self, path, tok, meta: dict | None = None):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, path / "model.safetensors")
        self.config.save_pretrained(path / "backbone")
        tok.save_pretrained(path / "tokenizer")
        (path / "decision.json").write_text(json.dumps({"readout": self.readout, **(meta or {})}, indent=2))

    @classmethod
    def load(cls, path):
        from transformers import AutoModel, AutoTokenizer, AutoConfig

        if not Path(path).exists():  # "user/name" on the Hugging Face Hub
            from huggingface_hub import snapshot_download

            path = snapshot_download(str(path))
        path = Path(path)
        meta = json.loads((path / "decision.json").read_text())
        cfg = AutoConfig.from_pretrained(path / "backbone")
        model = cls(AutoModel.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa"), meta["readout"])
        model.load_state_dict(load_file(path / "model.safetensors"))
        return model, AutoTokenizer.from_pretrained(path / "tokenizer"), meta


def decision_loss(logits, target, qtypes, rps_weight: float = 1.0):
    """Cross-entropy against a (possibly soft) target. Score adds a ranked probability score, so
    a near miss costs less than a far one. Returns one loss per question."""
    logp = F.log_softmax(logits, -1)
    ce = -(target * logp.masked_fill(target == 0, 0)).sum(-1)
    gap = (logp.exp().cumsum(-1) - target.cumsum(-1)) ** 2
    levels = (logits > NEG / 2).sum(-1)
    rps = gap.sum(-1) / (levels - 1).clamp_min(1)
    return ce + rps_weight * rps * (qtypes == TYPES.index("score"))


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
