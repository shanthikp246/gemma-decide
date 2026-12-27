"""Public datasets that no model trains on, used only to decide which checkpoint to keep.

Choosing a checkpoint on rows of the training tasks rewards a model for specialising. These five
sets cover all three question types and are separate from the sets we report (SNIPS, TREC, JevBench).
"""
from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
from pathlib import Path

from .prompt import Question
from .synth import onehot, yesno

GH = "https://raw.githubusercontent.com/"
TWEET = GH + "cardiffnlp/tweeteval/main/datasets/"
MED = GH + "sebischair/Medical-Abstracts-TC-Corpus/main/medical_tc_"
PIQA = GH + "ybisk/ybisk.github.io/master/piqa/data/valid"


def _get(url):
    with urllib.request.urlopen(url, timeout=120) as f:
        return f.read().decode("utf-8")


def rows(get=_get):
    lines = lambda u: get(u).splitlines()
    for text, l in zip(lines(TWEET + "irony/test_text.txt"), lines(TWEET + "irony/test_labels.txt")):
        yield "dev_irony", text, yesno("Is the writer being ironic or sarcastic?", l == "1")
    names = ["anger", "joy", "optimism", "sadness"]
    for text, l in zip(lines(TWEET + "emotion/test_text.txt"), lines(TWEET + "emotion/test_labels.txt")):
        yield "dev_emotion", text, Question("choice", "Which emotion is strongest in this post?", [(n, "") for n in names], onehot(int(l), 4))
    for text, l in zip(lines(TWEET + "sentiment/test_text.txt"), lines(TWEET + "sentiment/test_labels.txt")):
        yield "dev_sentiment", text, Question("score", "How positive is this post?", [(n, "") for n in ("negative", "neutral", "positive")], onehot(int(l), 3))
    names = {x["condition_label"]: x["condition_name"] for x in csv.DictReader(io.StringIO(get(MED + "labels.csv")))}
    keys = sorted(names)
    for x in csv.DictReader(io.StringIO(get(MED + "test.csv"))):
        yield "dev_medical", x["medical_abstract"], Question("choice", "Which group of conditions is this abstract about?", [(names[k], "") for k in keys], onehot(keys.index(x["condition_label"]), len(keys)))
    for line, l in zip(lines(PIQA + ".jsonl"), lines(PIQA + "-labels.lst")):
        x = json.loads(line)
        yield "dev_piqa", x["goal"], Question("choice", "Which of these would work?", [(x["sol1"], ""), (x["sol2"], "")], onehot(int(l), 2))


def build(path: Path, per_task: int = 200, get=_get):
    from collections import defaultdict

    by = defaultdict(list)
    for task, state, q in rows(get):
        by[task].append({"task": task, "state": state, "questions": [q.to_json()]})
    r = random.Random(0)
    with open(path, "w") as f:
        for _, v in sorted(by.items()):
            for x in r.sample(v, min(per_task, len(v))):
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
