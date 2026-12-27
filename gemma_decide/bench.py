"""Latency against question count: one tree-packed sequence, or one sequence per question."""
from __future__ import annotations

import statistics
import time

from .infer import Decider


def bench(args):
    d = Decider(args.checkpoint, args.device)
    line = "ticket 1042 | from Ana | team billing | priority high\n"
    state = line * (args.state_tokens // len(d.enc._ids(line)))
    print(f"state: {len(d.enc.state(state))} tokens on {d.device}\n{'questions':>9} {'tree ms':>9} {'separate ms':>12} {'max diff':>9}")
    for n in (1, 2, 4, 8, 16, 32):
        qs = {f"q{i}": {"type": "choice", "instructions": f"Which team has ticket {i}?", "criteria": ["billing", "support", "sales", "legal"]} for i in range(n)}
        ms, res = {}, {}
        for tree in (True, False):
            d(state, qs, tree)  # warm up
            ts = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                res[tree] = d(state, qs, tree)["answers"]
                ts.append(1000 * (time.perf_counter() - t))
            ms[tree] = statistics.median(ts)
        gap = max(abs(res[True][k]["probabilities"][o] - res[False][k]["probabilities"][o]) for k in qs for o in res[True][k]["probabilities"])
        print(f"{n:9d} {ms[True]:9.1f} {ms[False]:12.1f} {gap:9.1e}")
