from __future__ import annotations

import torch

from .model import DecisionModel, collate, pick_device
from .prompt import TYPES, Encoder, Question


class Decider:
    """decider = Decider("runs/v1/best"); decider(state, {"team": {...}, "urgent": {...}})"""

    def __init__(self, checkpoint, device: str | None = None, max_path: int = 8192, max_request: int = 16384):
        self.device = pick_device(device)
        self.model, self.tok, self.meta = DecisionModel.load(checkpoint)
        self.model.to(self.device).eval()
        self.enc = Encoder(self.tok, self.model.vocab_size, max_path)
        self.max_request = max_request

    @torch.no_grad()
    def __call__(self, state, questions: dict[str, dict], tree: bool = True) -> dict:
        if not questions:
            raise ValueError("ask at least one question")
        qs = [Question.from_request(q) for q in questions.values()]
        s = self.enc.state(state)
        # tree=False sends every question as its own sequence; same answers, more work
        packed = [self.enc.pack(s, qs)] if tree else [self.enc.pack(s, [q]) for q in qs]
        n = sum(len(p.input_ids) for p in packed)
        if tree and n > self.max_request:
            raise ValueError(f"request is {n} tokens; the limit is {self.max_request}. Send fewer questions at once.")
        ty = torch.tensor([TYPES.index(q.type) for q in qs], device=self.device)
        z = self.model(collate(packed, self.tok.pad_token_id, self.device), ty)
        temp = torch.tensor([self.meta["temperature"][q.type] for q in qs], device=self.device)
        p = (z / temp[:, None]).softmax(-1).cpu().tolist()

        answers = {}
        for key, q, row in zip(questions, qs, p):
            probs = {name: row[i] for i, (name, _) in enumerate(q.options)}
            if q.type == "noul":
                answers[key] = {"type": "noul", "probability": row[0]}
            else:
                answers[key] = {"type": q.type, "answer": max(probs, key=probs.get), "probabilities": probs}
                if q.type == "score":
                    answers[key]["expected_level"] = sum((i + 1) * row[i] for i in range(len(q.options)))
        return {"answers": answers, "input_tokens": n}
