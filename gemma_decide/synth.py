"""Questions whose answers a program can work out, so every label is exact.

Where the truth is a spread (a marble draw, a stated forecast, a question the state does not
answer) the target is that spread. This is what teaches the model to be unsure when it should be.
Each family returns (state, [Question, ...]).
"""
from __future__ import annotations

import random

from .prompt import Question

COLOURS = ["red", "green", "blue", "yellow", "black", "white", "orange", "purple"]
NAMES = ["Ana", "Ben", "Chidi", "Divya", "Elif", "Farid", "Grace", "Hiro", "Ines", "Jonas", "Kofi", "Lena"]
CITIES = ["Lisbon", "Osaka", "Denver", "Pune", "Oslo", "Lima", "Accra", "Hanoi"]


def onehot(i, n):
    return [float(j == i) for j in range(n)]


def yesno(text, p):
    return Question("noul", text, target=[float(p), 1 - float(p)])


def choice(text, names, target):
    return Question("choice", text, [(str(n), "") for n in names], target)


def _numeric_choice(r, text, answer, spread, fmt=str):
    vals = {answer}
    while len(vals) < 4:
        vals.add(answer + r.choice([-1, 1]) * r.randint(1, max(3, spread)))
    vals = sorted(vals)
    return choice(text, [fmt(v) for v in vals], onehot(vals.index(answer), 4))


def bag(r: random.Random):
    k = r.randint(2, 5)
    cols, counts = r.sample(COLOURS, k), [r.randint(1, 60) for _ in range(k)]
    if r.random() < 0.15:
        counts = [c if i == 0 else 0 for i, c in enumerate(counts)]
    tot, thing = sum(counts), r.choice(["marbles", "balls", "beads", "tokens"])
    state = f"A {r.choice(['bag', 'box', 'jar'])} holds " + ", ".join(f"{n} {c}" for n, c in zip(counts, cols)) + f" {thing}. One is drawn at random."
    j = r.randrange(k)
    return state, [
        choice(r.choice(["What colour is drawn?", "Which colour comes out?"]), cols, [c / tot for c in counts]),
        yesno(f"Is the one drawn {cols[j]}?", counts[j] / tot),
    ]


def dice(r):
    sides = r.choice([4, 6, 8, 10, 12, 20])
    t = r.randint(2, sides)
    who, col = r.choice(NAMES), r.choice(COLOURS)
    return f"{who} rolls a fair {col} {sides}-sided die, numbered 1 to {sides}, {r.choice(['once', 'one time'])} in {r.choice(CITIES)}.", [
        yesno(f"Is the result {t} or higher?", (sides - t + 1) / sides),
        yesno("Is the result an even number?", 0.5),
        choice("Which number comes up?", range(1, sides + 1), [1 / sides] * sides),
    ]


def stated_odds(r):
    p = r.randint(1, 99)
    a, b = r.choice([
        ("it will rain in {c} tomorrow", "Will it rain in {c} tomorrow?"),
        ("the {c} shipment will arrive late", "Will the {c} shipment arrive late?"),
        ("the {c} office will reopen this week", "Will the {c} office reopen this week?"),
        ("{n} will win the {c} election", "Will {n} win the {c} election?"),
    ])
    c, n = r.choice(CITIES), r.choice(NAMES)
    how = r.choice([f"There is a {p}% chance that", f"The model puts the probability at {p / 100:.2f} that", f"Historically {p} times out of 100,"])
    return f"{how} {a.format(c=c, n=n)}.", [yesno(b.format(c=c, n=n), p / 100)]


def unstated(r):
    """The state answers one question and is silent on the other."""
    n, m = r.sample(NAMES, 2)
    cols, k = r.sample(COLOURS, r.randint(3, 6)), 0
    k = r.randrange(len(cols))
    state = f"{n}'s favourite colour is {cols[k]}. {m} works in {r.choice(CITIES)}."
    return state, [
        choice(f"What is {n}'s favourite colour?", cols, onehot(k, len(cols))),
        choice(f"What is {m}'s favourite colour?", cols, [1 / len(cols)] * len(cols)),
    ]


def order_record(r):
    st = ["pending", "packed", "shipped", "delivered", "returned"]
    o = {
        "order_id": r.randint(10000, 99999), "customer": r.choice(NAMES), "city": r.choice(CITIES),
        "status": r.choice(st), "items": r.randint(1, 12), "total": r.randint(5, 900),
        "gift": r.random() < 0.5, "days_since_delivery": r.randint(0, 60), "opened": r.random() < 0.5,
    }
    keys = list(o)
    r.shuffle(keys)
    t, days = r.randint(5, 900), r.choice([14, 30, 45])
    ok = o["days_since_delivery"] <= days and not o["opened"]
    return {k: o[k] for k in keys}, [
        choice("What is the status of this order?", st, onehot(st.index(o["status"]), 5)),
        choice("Which city is the order going to?", CITIES, onehot(CITIES.index(o["city"]), len(CITIES))),
        yesno(f"Is the order total above {t}?", o["total"] > t),
        yesno("Is this order a gift?", o["gift"]),
        yesno(f"Policy: a return is allowed within {days} days of delivery if the item is unopened. Is a return allowed?", ok),
    ]


def inbox(r):
    """A long state with many questions about it, each hitting a different row."""
    n = r.randint(5, 40)
    dep, pri = ["billing", "support", "sales", "legal", "security"], ["low", "normal", "high", "urgent"]
    rows = [(1000 + i, r.choice(NAMES), r.choice(dep), r.choice(pri)) for i in r.sample(range(900), n)]
    state = "\n".join(f"ticket {i} | from {w} | team {d} | priority {p}" for i, w, d, p in rows)
    qs = []
    for i, w, d, p in r.sample(rows, min(5, n)):
        qs.append(r.choice([
            lambda: choice(f"Which team has ticket {i}?", dep, onehot(dep.index(d), 5)),
            lambda: Question("score", f"How high is the priority of ticket {i}?", [(x, "") for x in pri], onehot(pri.index(p), 4)),
            lambda: yesno(f"Is ticket {i} urgent?", p == "urgent"),
        ])())
    return state, qs


def checks(r):
    names = r.sample(["build", "lint", "unit tests", "types", "docs", "security scan", "licence", "coverage", "e2e"], r.randint(4, 8))
    p = r.random()
    res = [r.random() < p for _ in names]
    fails = res.count(False)
    levels = ["no failed checks", "one failed check", "two failed checks", "three failed checks", "four or more failed checks"]
    return "\n".join(f"{n}: {'pass' if ok else 'FAIL'}" for n, ok in zip(names, res)), [
        Question("score", "Rate how many checks failed.", [(x, "") for x in levels], onehot(min(fails, 4), 5)),
        yesno("Did every check pass?", fails == 0),
        yesno(f"Did the {names[0]} check pass?", res[0]),
    ]


def arithmetic(r):
    a, b = r.randint(2, 99), r.randint(2, 99)
    sym, val = r.choice([("+", a + b), ("-", a - b), ("x", a * (b % 10 + 1))])
    if sym == "x":
        b = b % 10 + 1
    t = val + r.choice([-1, 1]) * r.randint(1, 20)
    return f"Calculate {a} {sym} {b}.", [_numeric_choice(r, "What is the result?", val, 12), yesno(f"Is the result greater than {t}?", val > t)]


def units(r):
    a, b, f = r.choice([("km", "m", 1000), ("m", "cm", 100), ("hours", "minutes", 60), ("minutes", "seconds", 60), ("kg", "g", 1000), ("days", "hours", 24), ("feet", "inches", 12), ("weeks", "days", 7)])
    n = r.randint(2, 600)
    opts = sorted({n * f, n * f * 10, n * f + f, n * f - f})
    return f"{n} {a}", [choice(f"How much is this in {b}?", opts, onehot(opts.index(n * f), len(opts)))]


# ---- added for data version 2: lookups that start easy, option descriptions, long rating scales ----
def _code(r):
    return r.choice([lambda: str(r.randint(1, 9999)), lambda: f"{r.choice('ABCDEFGHJK')}{r.randint(1, 99)}", lambda: f"{r.choice(COLOURS)}-{r.randint(1, 50)}"])()


def lookup(r):
    """Find one row by its key. Mostly short lists, with a tail of long ones."""
    n = 1 + int(29 * r.random() ** 2)
    fields = {
        "owner": NAMES, "site": CITIES, "status": ["open", "blocked", "waiting", "done"], "colour": COLOURS,
        "risk": ["none", "minor", "moderate", "serious", "critical"],
    }
    use = r.sample(list(fields), r.randint(2, 4))
    make = r.choice([_code, lambda r: str(r.randint(1, 60)), lambda r: str(r.randint(10000, 99999))])
    keys = []
    while len(keys) < n:
        k = make(r)
        if k not in keys:
            keys.append(k)
    noun = r.choice(["item", "case", "job", "parcel", "request"])
    rows = [(k, {f: r.choice(fields[f]) for f in use}) for k in keys]
    style = r.randrange(4)
    if style == 0:
        state = f"{noun} | " + " | ".join(use) + "\n" + "\n".join(f"{k} | " + " | ".join(v.values()) for k, v in rows)
    elif style == 1:
        state = "\n".join(f"{noun} {k}: " + ", ".join(f"{f} {x}" for f, x in v.items()) for k, v in rows)
    elif style == 2:
        state = [{noun: k, **v} for k, v in rows]
    else:
        state = "\n\n".join(f"[{k}]\n" + "\n".join(f"{f}: {x}" for f, x in v.items()) for k, v in rows)
    qs = []
    for k, v in r.sample(rows, min(n, 5)):
        f = r.choice(use)
        vals = fields[f]
        if r.random() < 0.35:
            x = v[f] if r.random() < 0.5 else r.choice(vals)
            qs.append(yesno(r.choice([f"Is the {f} of {noun} {k} {x}?", f"For {noun} {k}, is {f} equal to {x}?"]), v[f] == x))
        elif f == "risk":
            qs.append(Question("score", f"Rate the risk of {noun} {k}.", [(x, "") for x in vals], onehot(vals.index(v[f]), len(vals))))
        else:
            qs.append(choice(r.choice([f"What is the {f} of {noun} {k}?", f"Give the {f} for {noun} {k}."]), vals, onehot(vals.index(v[f]), len(vals))))
    return state, qs


def compare(r):
    """Which of several numbers is largest or smallest."""
    n = r.randint(2, 6)
    what, unit = r.choice([("weight", "kg"), ("length", "cm"), ("price", "dollars"), ("score", "points"), ("distance", "km")])
    top = r.choice([20, 100, 1000, 10000])
    names, vals = r.sample(NAMES, n), r.sample(range(1, top + 1), n)
    big = r.random() < 0.5
    i = vals.index(max(vals) if big else min(vals))
    a, b = r.sample(range(n), 2)
    return "; ".join(f"{x}: {what} {v} {unit}" for x, v in zip(names, vals)), [
        choice(f"Who has the {'highest' if big else 'lowest'} {what}?", names, onehot(i, n)),
        yesno(f"Is the {what} for {names[a]} greater than for {names[b]}?", vals[a] > vals[b]),
    ]


def scale(r):
    """Rating scales of 2 to 10 levels, each level described by the range it covers."""
    k = r.randint(2, 10)
    step = r.choice([1, 2, 5, 10, 25])
    v = r.randint(0, k * step - 1)
    what = r.choice(["wait time in minutes", "number of complaints", "noise reading", "queue length", "pages reviewed"])
    names = [f"level {i + 1}" for i in range(k)] if r.random() < 0.5 else [f"{chr(65 + i)}" for i in range(k)]
    cover = [str(i) if step == 1 else f"{i * step} to {i * step + step - 1}" for i in range(k)]
    opts = list(zip(names, cover)) if r.random() < 0.7 else [(c, "") for c in cover]
    return f"{what}: {v}. Recorded by {r.choice(NAMES)} in {r.choice(CITIES)}.", [
        Question("score", f"Rate the {what} on the scale given.", opts, onehot(v // step, k))
    ]


def rules(r):
    """Apply a stated rule with two or three conditions. Outcomes come with descriptions."""
    age, spend, member, days = r.randint(16, 80), r.randint(5, 500), r.random() < 0.5, r.randint(0, 60)
    lim, amt, win = r.choice([18, 21, 25, 65]), r.choice([50, 100, 250]), r.choice([7, 14, 30])
    conds = r.sample([
        (f"the customer is at least {lim}", age >= lim), (f"the order is over {amt} dollars", spend > amt),
        ("the customer is a member", member), (f"the request came within {win} days", days <= win),
    ], r.randint(1, 3))
    every = r.random() < 0.6
    ok = (all if every else any)(c for _, c in conds)
    rule = f"Approve if {'all' if every else 'any'} of these hold: " + "; ".join(t for t, _ in conds) + ". Otherwise decline."
    facts = [f"age {age}", f"order {spend} dollars", "member" if member else "not a member", f"requested after {days} days"]
    r.shuffle(facts)
    state = f"Rule: {rule}\nRequest from {r.choice(NAMES)}: " + ", ".join(facts) + "."
    text = "Does the rule approve this request?"
    if r.random() < 0.5:
        text += '\n{"true": "The rule approves it", "false": "The rule declines it"}'
    return state, [
        yesno(text, ok),
        Question("choice", "What is the outcome?", [("approve", "The rule is satisfied"), ("decline", "The rule is not satisfied")], onehot(0 if ok else 1, 2)),
        yesno(f"Is it true that {conds[0][0]}?", conds[0][1]),
    ]


def many_options(r):
    """More options than any public set has, up to the limit of 255."""
    n = r.randint(100, 255)
    kind = r.choice(["zone", "bay", "gate", "locker"])
    nums = r.sample(range(1, 1000), n)
    i = r.randrange(n)
    return f"{r.choice(NAMES)} asked for the delivery to go to {kind} {nums[i]} in {r.choice(CITIES)}.", [
        choice(f"Which {kind} is it?", [f"{kind} {x}" for x in nums], onehot(i, n))
    ]


# ---- held out of training: they measure transfer to question families never seen ----
def dates(r):
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ev = r.sample(["the audit", "the launch", "the review", "the offsite", "the migration"], 3)
    ds = r.sample([(y, m, d) for y in (2024, 2025, 2026) for m in range(12) for d in range(1, 29)], 3)
    first = min(range(3), key=lambda i: ds[i])
    return "; ".join(f"{e}: {d} {mon[m]} {y}" for e, (y, m, d) in zip(ev, ds)), [
        choice("Which happens first?", ev, onehot(first, 3)),
        yesno(f"Does {ev[0]} happen before {ev[1]}?", ds[0] < ds[1]),
    ]


def stock_level(r):
    cap = r.choice([50, 100, 200])
    n = r.randint(0, cap)
    names = ["empty or nearly empty (under 20%)", "low (20% to 40%)", "about half (40% to 60%)", "well stocked (60% to 80%)", "full or nearly full (80% or more)"]
    return f"Shelf {r.randint(1, 99)}: {n} units in stock, capacity {cap}.", [
        Question("score", "How well stocked is this shelf?", [(x, "") for x in names], onehot(min(n * 5 // cap, 4), 5))
    ]


TRAIN = {f.__name__: f for f in (bag, dice, stated_odds, unstated, order_record, inbox, checks, arithmetic, units)}
HELD_OUT = {f.__name__: f for f in (dates, stock_level)}
TRAIN_V2 = {f.__name__: f for f in (lookup, compare, scale, rules, many_options)}
