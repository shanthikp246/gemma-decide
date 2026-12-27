"""Build the training mix as JSONL. One row = one state plus every question about it.

    {"task": ..., "state": ..., "questions": [{"type", "instructions", "options", "target"}]}

Splits:  train | calib (fits the temperatures) | test (seen tasks, unseen rows) |
         transfer (tasks that never appear in training)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from . import synth
from .prompt import Question, shuffled
from .synth import onehot, yesno

GH = "https://raw.githubusercontent.com/"
URLS = {
    "banking_train.csv": GH + "PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "banking_test.csv": GH + "PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
    "clinc.json": GH + "clinc/oos-eval/master/data/data_full.json",
    "ag_train.csv": GH + "mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "ag_test.csv": GH + "mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
    "goemo_train.tsv": GH + "google-research/google-research/master/goemotions/data/train.tsv",
    "goemo_test.tsv": GH + "google-research/google-research/master/goemotions/data/test.tsv",
    "goemo_names.txt": GH + "google-research/google-research/master/goemotions/data/emotions.txt",
    "sst_train.txt": GH + "prrao87/fine-grained-sentiment/master/data/sst/sst_train.txt",
    "sst_test.txt": GH + "prrao87/fine-grained-sentiment/master/data/sst/sst_test.txt",
    "hate.csv": GH + "t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv",
    "sms.tsv": GH + "justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "hwu.csv": GH + "xliuhw/NLU-Evaluation-Data/master/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv",
    "trec_test.txt": GH + "AcademiaSinicaNLPLab/sentiment_dataset/master/data/TREC.test.all",
}
SNIPS = ["AddToPlaylist", "BookRestaurant", "GetWeather", "PlayMusic", "RateBook", "SearchCreativeWork", "SearchScreeningEvent"]
for _i in SNIPS:
    URLS[f"snips_{_i}.json"] = GH + f"sonos/nlu-benchmark/master/2017-06-custom-intent-engines/{_i}/validate_{_i}.json"


def fetch(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        if not (raw / name).exists():
            print("download", name, flush=True)
            data = urllib.request.urlopen(url, timeout=120).read()
            (raw / name).write_bytes(data)


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def words(label: str) -> str:
    return label.replace("_", " ").strip()


def label_question(r, texts, names, target, cap=None):
    """A choice question. In training (`cap` set) it sometimes shows only a subset of the
    labels, always keeping any that carry probability, so option counts vary."""
    idx = list(range(len(names)))
    if cap and len(names) > 6 and r.random() < 0.6:
        keep = [i for i in idx if target[i] > 0]
        rest = [i for i in idx if target[i] == 0]
        k = r.randint(max(2, len(keep)), max(len(keep), min(cap, len(names))))
        idx = sorted(keep + r.sample(rest, k - len(keep)))
    return Question("choice", r.choice(texts), [(names[i], "") for i in idx], [target[i] for i in idx])


def is_label(r, template, names, target):
    """Yes/no version of a label, balanced between the true label and a wrong one."""
    pos = max(range(len(names)), key=lambda i: target[i])
    i = pos if r.random() < 0.5 else r.randrange(len(names))
    return yesno(template.format(names[i]), target[i])


def public_tasks(raw: Path, r: random.Random):
    """Yields (split, task, state, questions). split is "train", "test" or "transfer"."""
    # BANKING77
    T = ["What does the customer want?", "Which intent matches this message?", "Classify this banking question."]
    tr = list(csv.DictReader(io.StringIO(_read(raw / "banking_train.csv"))))
    names = sorted({x["category"] for x in tr})
    ix, nice = {n: i for i, n in enumerate(names)}, [words(n) for n in names]
    for split, f in (("train", "banking_train.csv"), ("test", "banking_test.csv")):
        for x in csv.DictReader(io.StringIO(_read(raw / f))):
            t = onehot(ix[x["category"]], len(names))
            qs = [label_question(r, T, nice, t, 77 if split == "train" else None)]
            if split == "train":
                qs.append(is_label(r, "Is this message about: {}?", nice, t))
            yield split, "banking77", x["text"], qs

    # CLINC150, with out-of-scope as a real option
    d = json.loads(_read(raw / "clinc.json"))
    names = sorted({l for _, l in d["train"]})
    nice = [words(n) for n in names] + ["none of these"]
    ix = {n: i for i, n in enumerate(names)} | {"oos": len(names)}
    T = ["What is the user asking the assistant to do?", "Pick the intent of this request.", "Which skill should handle this?"]
    for split, parts in (("train", ("train", "oos_train", "val", "oos_val")), ("test", ("test", "oos_test"))):
        for part in parts:
            for text, l in d[part]:
                t = onehot(ix[l], len(nice))
                qs = [label_question(r, T, nice, t, 151 if split == "train" else None)]
                if split == "train" and l != "oos":
                    qs.append(is_label(r, "Is the request about: {}?", nice[:-1], t[:-1]))
                yield split, "clinc150", text, qs

    # AG News: single articles, and digests of several articles for long states with many questions
    cats = ["world", "sports", "business", "science and technology"]
    for split, f in (("train", "ag_train.csv"), ("test", "ag_test.csv")):
        rows = [(int(a) - 1, f"{b}. {c}".replace("\\", " ")) for a, b, c in csv.reader(io.StringIO(_read(raw / f)))]
        r.shuffle(rows)
        n = 12000 if split == "train" else 2000
        for l, text in rows[:n]:
            yield split, "ag_news", text, [label_question(r, ["What is this article about?", "Which section does this belong in?"], cats, onehot(l, 4))]
        pos, made = n, 0
        while made < (1500 if split == "train" else 200):
            k = r.randint(3, 15)
            batch, pos, made = rows[pos : pos + k], pos + k, made + 1
            state = "\n\n".join(f"[{i + 1}] {t}" for i, (_, t) in enumerate(batch))
            yield split, "news_digest", state, [
                label_question(r, [f"Which section does article {i + 1} belong in?"], cats, onehot(batch[i][0], 4))
                for i in sorted(r.sample(range(len(batch)), min(4, len(batch))))
            ]

    # GoEmotions: several raters' labels, so the target is spread over them
    names = _read(raw / "goemo_names.txt").split()
    for split, f in (("train", "goemo_train.tsv"), ("test", "goemo_test.tsv")):
        rows = [l.split("\t") for l in _read(raw / f).splitlines() if l.strip()]
        r.shuffle(rows)
        for text, labels, _ in rows[: 15000 if split == "train" else 2000]:
            on = [int(i) for i in labels.split(",")]
            t = [1 / len(on) if i in on else 0.0 for i in range(len(names))]
            i = r.choice(on) if r.random() < 0.5 else r.randrange(len(names))
            yield split, "goemotions", text, [
                label_question(r, ["Which emotion does this comment express?"], names, t, 28 if split == "train" else None),
                yesno(f"Does the writer express {names[i]}?", float(i in on)),
            ]

    # SST-5: the public ordinal task
    stars = ["very negative", "negative", "neutral", "positive", "very positive"]
    for split, f in (("train", "sst_train.txt"), ("test", "sst_test.txt")):
        for line in _read(raw / f).splitlines():
            l, text = line.split("\t", 1)
            yield split, "sst5", text, [Question("score", r.choice(["How positive is this review?", "Rate the sentiment."]), [(s, "") for s in stars], onehot(int(l[-1]) - 1, 5))]

    # Hate / offensive speech: real vote shares
    rows = list(csv.DictReader(io.StringIO(_read(raw / "hate.csv"))))
    r.shuffle(rows)
    for j, x in enumerate(rows):
        v = [int(x[k]) for k in ("hate_speech", "offensive_language", "neither")]
        s = sum(v)
        yield "test" if j < 2000 else "train", "moderation_votes", x["tweet"], [
            label_question(r, ["How would a moderator label this post?"], ["hate speech", "offensive but not hate speech", "neither"], [a / s for a in v]),
            yesno("Would a moderator call this hate speech?", v[0] / s),
        ]
        if j == 9999:
            break

    # SMS spam
    rows = [l.split("\t", 1) for l in _read(raw / "sms.tsv").splitlines() if "\t" in l]
    r.shuffle(rows)
    for j, (l, text) in enumerate(rows):
        yield "test" if j < 1000 else "train", "sms_spam", text, [yesno(r.choice(["Is this message spam?", "Is this an unsolicited promotion or scam?"]), l == "spam")]

    # HWU64: home-assistant requests, by scenario
    rows = [x for x in csv.DictReader(io.StringIO(_read(raw / "hwu.csv")), delimiter=";") if x["answer"] and x["answer"] != "null"]
    names = sorted({x["scenario"] for x in rows})
    r.shuffle(rows)
    for j, x in enumerate(rows[:12000]):
        yield "test" if j < 1500 else "train", "hwu_scenario", x["answer"], [
            label_question(r, ["Which part of the home assistant should handle this?"], [words(n) for n in names], onehot(names.index(x["scenario"]), len(names)))
        ]

    # Never trained on
    kinds = [("description", "a definition, reason or explanation"), ("entity", "a thing: animal, product, colour, event..."),
             ("abbreviation", "what letters stand for, or the short form"), ("human", "a person or group"),
             ("location", "a place"), ("number", "a count, date, size or other number")]
    for line in _read(raw / "trec_test.txt").splitlines():
        l, text = line.split(" ", 1)
        yield "transfer", "trec", text, [Question("choice", "What kind of answer does this question ask for?", kinds, onehot(int(l), 6))]
    nice = ["add to playlist", "book restaurant", "get weather", "play music", "rate book", "search creative work", "search screening event"]
    for k, i in enumerate(SNIPS):
        for ex in json.loads(_read(raw / f"snips_{i}.json"))[i]:
            t = onehot(k, 7)
            yield "transfer", "snips", "".join(p["text"] for p in ex["data"]).strip(), [
                Question("choice", "What does the user want?", [(n, "") for n in nice], t),
                is_label(r, "Does the user want to: {}?", nice, t),
            ]


# What each label means, for training on options that carry a description
DESCRIPTIONS = {
    "ag_news": {"world": "International affairs, governments and conflicts", "sports": "Games, teams, athletes and results",
                "business": "Companies, markets and the economy", "science and technology": "Research, computing, gadgets and space"},
    "moderation_votes": {"hate speech": "Attacks or demeans people for belonging to a group", "offensive but not hate speech": "Vulgar or insulting, but not aimed at a protected group",
                         "neither": "Nothing hateful or offensive"},
    "hwu_scenario": {
        "alarm": "Setting, changing or checking alarms", "audio": "Volume and sound settings", "calendar": "Events, meetings and reminders",
        "cooking": "Recipes and how to prepare food", "datetime": "The current time or date, and time zones", "email": "Reading, writing or searching mail",
        "general": "Small talk, jokes and feedback to the assistant", "iot": "Lights, plugs, cleaning and other smart devices",
        "lists": "Creating, reading or changing lists", "music": "Music preferences and what is playing", "news": "Headlines and current events",
        "play": "Starting music, radio, podcasts, audiobooks or games", "qa": "Facts, definitions, sums and prices",
        "recommendation": "Suggestions for places, films or events", "social": "Posting to or reading social networks",
        "takeaway": "Ordering food or checking an order", "transport": "Trains, taxis, traffic and directions", "weather": "Forecasts and conditions"},
}
DESCRIPTIONS["news_digest"] = DESCRIPTIONS["ag_news"]


def describe(q: Question, task: str, r: random.Random) -> Question:
    """Rewrite some training questions so the meaning sits in the description: either next to the
    usual name, or behind a key that says nothing by itself."""
    if q.type != "choice" or any(d for _, d in q.options):
        return q
    known, x = DESCRIPTIONS.get(task, {}), r.random()
    opts = q.options
    if known and x < 0.4:
        opts = [(n, known[n]) for n, _ in opts]
    elif 0.4 <= x < 0.55 and len(opts) <= 77:
        style = r.choice(["c{}", "{}", "option_{}", "team_{}"])
        keys = r.sample(range(1, 1000), len(opts))  # random numbers, so a key never hints at the order
        opts = [(style.format(k), known.get(n, n)) for k, (n, _) in zip(keys, opts)]
    return Question(q.type, q.instructions, opts, q.target)


def _key(state) -> str:
    s = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
    return " ".join(s.lower().split())


def build(out: Path, seed: int = 0, synth_per_family: int = 6000, calib_frac: float = 0.05, offline: bool = False):
    r = random.Random(seed)
    if not offline:
        fetch(out / "raw")
    splits = defaultdict(list)
    seen = {}  # state -> split; evaluation rows are claimed first so nothing leaks into training

    rows = [] if offline else list(public_tasks(out / "raw", r))
    for split, fams, n in (("train", synth.TRAIN, synth_per_family), ("test", synth.TRAIN, 400), ("transfer", synth.HELD_OUT, 600)):
        for name, fn in fams.items():
            rows += [(split, f"synth_{name}", *fn(r)) for _ in range(n)]

    # Added after the first version, with their own generator and at the end, so the rows and option
    # order of the original test and transfer sets stay exactly as they were
    r2 = random.Random(seed + 1)
    few = {"many_options": 0.25}  # these are long, and their only job is to exercise the high tags
    for split, n in (("test", 400), ("train", synth_per_family)):
        for name, fn in synth.TRAIN_V2.items():
            rows += [(split, f"synth_{name}", *fn(r2)) for _ in range(int(n * few.get(name, 1)))]

    rows.sort(key=lambda x: x[0] == "train")  # stable: test and transfer first
    dropped = Counter()
    for split, task, state, qs in rows:
        k = _key(state)
        if split == "train" and int(hashlib.md5(k.encode()).hexdigest(), 16) % 10000 < calib_frac * 10000:
            split = "calib"
        if seen.setdefault(k, split) != split:
            dropped[task] += 1
            continue
        # Generators list options in sorted order, which would let position give the answer away
        qs = [shuffled(q, r)[0] for q in qs]
        if split in ("train", "calib"):
            qs = [describe(q, task, r2) for q in qs]
        splits[split].append({"task": task, "state": state, "questions": [q.to_json() for q in qs]})
    for split, items in splits.items():
        r.shuffle(items)
        with open(out / f"{split}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        q = Counter(q["type"] for it in items for q in it["questions"])
        print(f"{split:9s} {len(items):7,d} states  {sum(q.values()):7,d} questions  {dict(q)}")
    print("dropped because the state is already in another split:", dict(dropped))


def load(path) -> list[dict]:
    rows = [json.loads(l) for l in open(path)]
    for x in rows:
        x["questions"] = [Question.from_json(q) for q in x["questions"]]
    return rows
