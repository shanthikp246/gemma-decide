"""Turn (state, questions) into one tree-packed token sequence.

Layout of a packed sequence:

    [BOS state........][question 1 ... READOUT][question 2 ... READOUT] ...
     branch 0           branch 1                branch 2

Reserved tokens are *virtual*: their ids start at `vocab_size`, so the tokenizer can never
produce them and text inside a state cannot forge an option tag. Their embedding rows live in
the model (see model.py), not in the tokenizer.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from functools import lru_cache

MAX_OPTIONS = 255
MAX_LEVELS = 10

# Slot layout (offsets from vocab_size)
READOUT = 0
YES = 1
NO = 2
LEVEL0 = 3
OPT0 = LEVEL0 + MAX_LEVELS
N_SLOTS = OPT0 + MAX_OPTIONS

TYPES = ("choice", "noul", "score")


@dataclass
class Question:
    """`options` is a list of (name, description). For score it runs from lowest to highest level.
    For noul it is always yes, no. `target` is a probability per option, or None at inference."""

    type: str
    instructions: str
    options: list[tuple[str, str]] = field(default_factory=list)
    target: list[float] | None = None
    tag_ids: list[int] | None = None  # choice, training only: which option tags to use

    def __post_init__(self):
        if self.type not in TYPES:
            raise ValueError(f"unknown question type {self.type!r}; expected one of {TYPES}")
        if self.type == "noul":
            if not self.options:
                self.options = [("yes", ""), ("no", "")]
            if len(self.options) != 2:
                raise ValueError("a noul question has exactly two options: yes, no")
        limit = {"choice": MAX_OPTIONS, "noul": 2, "score": MAX_LEVELS}[self.type]
        if not 2 <= len(self.options) <= limit:
            raise ValueError(f"{self.type} needs 2 to {limit} options, got {len(self.options)}")
        self.options = [(str(n), str(d or "")) for n, d in self.options]
        if self.target is not None:
            if len(self.target) != len(self.options):
                raise ValueError("target and options differ in length")
            if min(self.target) < 0 or abs(sum(self.target) - 1) > 1e-3:
                raise ValueError(f"target is not a probability distribution: {self.target}")

    @classmethod
    def from_request(cls, q: dict) -> "Question":
        """Parse one question of a request: {"type", "instructions", "criteria"}."""
        criteria = q.get("criteria")
        if q["type"] == "noul":
            opts = []  # yes/no is fixed; free-text criteria are appended to the instructions
            text = q["instructions"]
            if criteria:
                text += "\n" + (criteria if isinstance(criteria, str) else json.dumps(criteria, ensure_ascii=False))
            return cls("noul", text, opts)
        if isinstance(criteria, dict):
            opts = [(k, v) for k, v in criteria.items()]
        else:
            opts = [(c, "") for c in (criteria or [])]
        return cls(q["type"], q["instructions"], opts)

    def slots(self) -> list[int]:
        """Reserved token for each option. Score levels are tied to rank, not to display order."""
        if self.type == "noul":
            return [YES, NO]
        if self.tag_ids is not None:
            return [OPT0 + i for i in self.tag_ids]
        base = LEVEL0 if self.type == "score" else OPT0
        return [base + i for i in range(len(self.options))]

    def to_json(self) -> dict:
        return {"type": self.type, "instructions": self.instructions, "options": self.options, "target": self.target}

    @classmethod
    def from_json(cls, d: dict) -> "Question":
        return cls(d["type"], d["instructions"], [tuple(o) for o in d["options"]], d.get("target"))


def shuffled(q: Question, rng: random.Random, spread: float = 0.0) -> tuple[Question, list[int] | None]:
    """Training-time shuffle. Choice: options move to new slots. Score: only the display order
    changes, so a level keeps its token. With probability `spread` a choice question draws its tags
    from all 255 instead of the first n, so that the rarely needed ones get trained too.
    Returns (question, display_order)."""
    n = len(q.options)
    order = list(range(n))
    if q.type == "choice":
        rng.shuffle(order)
        target = None if q.target is None else [q.target[i] for i in order]
        tags = rng.sample(range(MAX_OPTIONS), n) if spread and rng.random() < spread else None
        return Question("choice", q.instructions, [q.options[i] for i in order], target, tags), None
    if q.type == "score":
        r = rng.random()  # rubrics usually arrive low-to-high or high-to-low
        if r < 0.3:
            order.reverse()
        elif r < 0.5:
            rng.shuffle(order)
    return q, order


def state_text(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=1)


@dataclass
class Packed:
    input_ids: list[int]
    position_ids: list[int]
    branch_ids: list[int]  # 0 = state, i = question i
    readouts: list[int]  # index of each question's readout token
    slots: list[list[int]]  # per question: reserved token of each option
    tags: list[list[int]]  # per question: index of each option's tag in the sequence


class Encoder:
    def __init__(self, tokenizer, vocab_size: int, max_path: int = 8192):
        self.tok = tokenizer
        self.vocab_size = vocab_size
        self.max_path = max_path  # state + any one question
        self._cached = lru_cache(maxsize=50_000)(self._tokenize)  # labels repeat constantly
        self.bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    def _ids(self, text: str) -> tuple[int, ...]:
        return self._cached(text) if len(text) < 200 else self._tokenize(text)

    def _tokenize(self, text: str) -> tuple[int, ...]:
        # split_special_tokens: "<bos>" typed by a user is plain text, not a control token
        return tuple(self.tok(text, add_special_tokens=False, split_special_tokens=True)["input_ids"])

    def state(self, state, max_tokens: int | None = None) -> list[int]:
        # EmbeddingGemma's own document prefix, so the state looks like its training inputs
        ids = self.bos + list(self._ids(f"title: none | text: {state_text(state)}\n"))
        return ids if max_tokens is None else ids[:max_tokens]

    def question(self, q: Question, display_order: list[int] | None = None):
        """Returns ids, tag offsets (in option order). Each tag comes AFTER its option text."""
        slots = q.slots()
        ids = list(self._ids(f"task: classification | query: {q.instructions}\n"))
        tags = [0] * len(slots)
        for i in display_order or range(len(slots)):
            name, desc = q.options[i]
            ids += self._ids(f"{name}: {desc}" if desc else name)
            tags[i] = len(ids)
            ids.append(self.vocab_size + slots[i])
        ids.append(self.vocab_size + READOUT)
        return ids, tags

    def pack(self, state_ids: list[int], questions: list[Question], orders=None) -> Packed:
        s = len(state_ids)
        out = Packed(list(state_ids), list(range(s)), [0] * s, [], [], [])
        for b, q in enumerate(questions, start=1):
            ids, tags = self.question(q, orders[b - 1] if orders else None)
            if s + len(ids) > self.max_path:
                raise ValueError(
                    f"state ({s} tokens) + question {b} ({len(ids)} tokens) exceeds the {self.max_path}-token limit"
                )
            base = len(out.input_ids)
            out.input_ids += ids
            out.position_ids += range(s, s + len(ids))  # the positions it would have on its own
            out.branch_ids += [b] * len(ids)
            out.readouts.append(base + len(ids) - 1)
            out.slots.append(q.slots())
            out.tags.append([base + t for t in tags])
        return out
