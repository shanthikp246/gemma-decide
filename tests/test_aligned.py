import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from gemma_decide import aligned as al
from gemma_decide import devsets
from gemma_decide.cli import main
from gemma_decide.data import load
from gemma_decide.model import decision_loss
from gemma_decide.prompt import Question
from gemma_decide.stock import Embedder, embed_records
from gemma_decide.words import WordModel

from .test_decide import _word_base, few_items
from .tiny import make_tiny

KINDS = ["embedding", "encoder", "decoder"]
QS = [Question("choice", "Which?", [("red", ""), ("blue", "like the sky"), ("green", "")], [0, 1.0, 0]), Question("noul", "Is it red?", [], [0.2, 0.8]),
      Question("score", "How much?", [("low", ""), ("mid", ""), ("high", "")], [0, 0, 1.0])]
ROWS = [{"task": f"t{i}", "state": s, "questions": QS} for i, s in enumerate(["short", "a rather longer state that makes the others pad " * 3, {"a": 1}])]


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    d = tmp_path_factory.mktemp("b")
    e = make_tiny(d / "embedding")
    return {"embedding": str(e), **{k: _word_base(k, e, d / k) for k in ("encoder", "decoder")}}


@pytest.fixture(scope="module", params=KINDS)
def m(request, bases):
    return al.KINDS[request.param](bases[request.param], "cpu")


def test_batching_does_not_change_answers(m):
    one = [m.records([{**x, "questions": [q]}])[0]["z"] for x in ROWS for q in x["questions"]]
    for a, r in zip(one, m.records(ROWS, budget=100_000), strict=True):
        assert np.allclose(a, r["z"], atol=2e-3)


def test_step_zero_is_the_stock_model(bases):
    e = al.Hybrid(bases["embedding"], "cpu")
    stock = embed_records(Embedder(bases["embedding"], "cpu"), ROWS, "state")
    for a, b in zip(e.records(ROWS), stock, strict=True):
        assert np.allclose(a["z"] * 0.05, b["z"], atol=1e-4)
    c, w = al.Cloze(bases["encoder"], "cpu"), WordModel("encoder", bases["encoder"], "cpu")
    for a, b in zip(c.records(ROWS), w.cloze_records(ROWS), strict=True):
        assert np.allclose(a["z"], b["z"], atol=1e-4)


def test_reserved_tokens_start_as_their_letters(bases):
    """Before training, the recipe must equal the plain network reading the same text with letters."""
    o = al.Oumi(bases["decoder"], "cpu")
    it = o.item("a state", QS[0])
    ids = [o.like[i - o.V].item() if i >= o.V else i for i in it.ids]
    assert sum(i >= o.V for i in it.ids) == 3 and it.ids[-1] == o.w.tail[-1]
    full = o.w.net(input_ids=torch.tensor([ids])).logits[0, -1]
    assert torch.allclose(o.logits([it])[0], full[o.w.labels[:3]], atol=1e-4)


def test_shuffle_keeps_the_target_with_its_option(m):
    r = random.Random(0)
    for _ in range(20):
        q = m.item("s", QS[0], r).q
        assert q.target[[n for n, _ in q.options].index("blue")] == 1.0
    big = Question("choice", "?", [(f"o{i}", "") for i in range(40)], [float(i == 33) for i in range(40)])
    q = m.item("s", big, r).q
    assert dict(zip([n for n, _ in q.options], q.target))["o33"] == 1.0 and (len(q.options) == 6) == (m.kind == "encoder")


def test_dev_sets_parse():
    tw = devsets.TWEET
    files = {tw + "irony/test_text.txt": "x\ny", tw + "irony/test_labels.txt": "0\n1", tw + "emotion/test_text.txt": "x", tw + "emotion/test_labels.txt": "3",
             tw + "sentiment/test_text.txt": "x", tw + "sentiment/test_labels.txt": "2", devsets.MED + "labels.csv": "condition_label,condition_name\n1,a\n2,b",
             devsets.MED + "test.csv": 'condition_label,medical_abstract\n2,"t, u"', devsets.PIQA + ".jsonl": '{"goal":"g","sol1":"p","sol2":"q"}', devsets.PIQA + "-labels.lst": "1"}
    got = {t: q for t, _, q in devsets.rows(files.__getitem__)}
    assert len(got) == 5 and got["dev_irony"].target == [1.0, 0.0] and got["dev_medical"].target == [0, 1] and got["dev_piqa"].target == [0, 1]


@pytest.mark.parametrize("kind", KINDS)
def test_train_resume_and_reload(kind, bases, tmp_path, monkeypatch, capsys):
    few_items(monkeypatch)
    d, o = tmp_path / "d", tmp_path / "o"
    main(["data", "--out", str(d), "--offline", "--synth-per-family", "20"])
    with open(d / "dev.jsonl", "w") as f:
        for i in range(6):
            f.write(json.dumps({"task": "dev", "state": f"dev {i}", "questions": [QS[i % 3].to_json()]}) + "\n")
    cmd = ["aligned", "--kind", kind, "--base", bases[kind], "--data", str(d), "--out", str(o), "--steps", "48", "--minutes", "60", "--batch-tokens", "1024", "--accum", "1",
           "--checks", "2", "--val-per-task", "2", "--per-task", "2", "--calib-per-task", "3", "--device", "cpu", "--lr", "1e-3"]
    real, seen = al.write, []

    def stop(obj, p):
        real(obj, p)
        seen.append(p.name)
        if seen.count("trainer.pt") == 1 and p.name == "trainer.pt":
            raise KeyboardInterrupt

    monkeypatch.setattr(al, "write", stop)
    with pytest.raises(KeyboardInterrupt):
        main(cmd)
    main(cmd)
    text = capsys.readouterr().out
    assert "resumed at step" in text and "BEFORE AND AFTER" in text and "step 0:" in text
    rep = json.loads((o / "report.json").read_text())
    log = rep["checks"]
    assert [x["step"] for x in log] == sorted({x["step"] for x in log}) and log[0]["step"] == 0 and log[-1]["step"] == 48
    new = al.load_model(o / "final", "cpu")
    from gemma_decide.words import measure

    again = measure(new.records, d, 2, 3)
    assert again["test"] == {k: pytest.approx(v, abs=5e-3) for k, v in rep["reports"]["trained"]["test"].items()}


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_it_learns(kind, bases):
    from argparse import Namespace

    m = al.KINDS[kind](bases[kind], "cpu")
    a = Namespace(lr=3e-3, rank=8)
    m.start(ROWS, a)
    opt = torch.optim.Adam(m.params(a))
    m.train_mode(True)
    items = [m.item(x["state"], q) for x in ROWS for q in QS]
    ty = torch.tensor([al.TYPES.index(i.q.type) for i in items])
    y = torch.tensor([i.q.target + [0.0] * (3 - len(i.q.target)) for i in items])
    seen = []
    for _ in range(60):
        loss = decision_loss(m.logits(items), y, ty).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen.append(loss.item())
    assert seen[-1] < 0.6 * seen[0]


def test_gate_opens_and_drift_is_penalised(bases, tmp_path):
    from argparse import Namespace

    e = al.Hybrid(bases["embedding"], "cpu")
    e.start(ROWS, None)
    assert e.net.gate.abs().sum() == 0
    opt = torch.optim.Adam(e.params(Namespace(lr=1e-3)))
    e.train_mode(True)
    items = [e.item(x["state"], q) for x in ROWS for q in QS]
    ty = torch.tensor([al.TYPES.index(i.q.type) for i in items])
    y = torch.tensor([i.q.target + [0.0] * (3 - len(i.q.target)) for i in items])
    first = None
    for _ in range(30):
        loss = decision_loss(e.logits(items), y, ty).mean()
        drift = e.extra_loss()
        first = first if first is not None else (loss.item(), drift.item())
        opt.zero_grad()
        (loss + drift).backward()
        opt.step()
    assert first[1] == pytest.approx(0, abs=1e-4) and loss.item() < first[0] and (e.net.gate.abs() > 0.01).all()
