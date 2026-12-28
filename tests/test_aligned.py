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

KINDS = ["embedding", "encoder", "decoder", "oumi", "cloze"]
QS = [Question("choice", "Which?", [("red", ""), ("blue", "like the sky"), ("green", "")], [0, 1.0, 0]), Question("noul", "Is it red?", [], [0.2, 0.8]),
      Question("score", "How much?", [("low", ""), ("mid", ""), ("high", "")], [0, 0, 1.0])]
ROWS = [{"task": f"t{i}", "state": s, "questions": QS} for i, s in enumerate(["short", "a rather longer state that makes the others pad " * 3, {"a": 1}])]


@pytest.fixture(scope="module")
def bases(tmp_path_factory):
    d = tmp_path_factory.mktemp("b")
    e = make_tiny(d / "embedding")
    return {"embedding": str(e), **{k: _word_base(k, e, d / k) for k in ("encoder", "decoder")}, "oumi": _word_base("decoder", e, d / "oumi"), "cloze": _word_base("encoder", e, d / "cloze")}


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
    from argparse import Namespace

    d, w = al.Letters(bases["decoder"], "cpu"), WordModel("decoder", bases["decoder"], "cpu")
    d.start(ROWS, Namespace(rank=8))  # with the adapter in place, before any step
    for a, b in zip(d.records(ROWS), w.records(ROWS), strict=True):
        assert np.allclose(a["z"], b["z"], atol=1e-4)


def test_stock_answers_are_kept_only_where_right(bases):
    from argparse import Namespace

    d = al.Letters(bases["decoder"], "cpu")
    d.start(ROWS, Namespace(rank=8))
    q = QS[0]
    k = int(d.logits([d.item("s", q)])[0].argmax())
    with torch.no_grad():
        for n, p in d.net.named_parameters():
            if "lora_B" in n:
                p.add_(0.05 * torch.randn_like(p))
    d.train_mode(True)
    kept = []
    for j in (k, (k + 1) % 3):  # the label agrees with stock, then it does not
        d.logits([d.item("s", Question("choice", q.instructions, q.options, [float(i == j) for i in range(3)]))])
        kept.append(d.extra_loss().item())
    assert kept[0] > 0 and kept[1] == 0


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
        it = m.item("s", QS[0], r)
        q = it.q
        if m.kind == "decoder":  # the question stays as it is; labels move with the shown order
            ids, at = it.pair
            shown = sorted(range(3), key=lambda i: at[i])
            assert m.w.encode("s", q, shown) == (ids, at)
            text = m.w.content("s", q, shown)
            assert all(f"{m.w.names[k]}. {n}" in text for (n, _), k in zip(q.options, at))
        assert q.target[[n for n, _ in q.options].index("blue")] == 1.0
    big = Question("choice", "?", [(f"o{i}", "") for i in range(40)], [float(i == 33) for i in range(40)])
    q = m.item("s", big, r).q
    assert dict(zip([n for n, _ in q.options], q.target))["o33"] == 1.0 and (len(q.options) == 6) == (m.kind == "cloze")


def test_training_batches_count_the_embedded_options(bases):
    """77 options per question once filled the GPU: the limit has to cover their texts as well."""
    e, r = al.Hybrid(bases["embedding"], "cpu"), random.Random(0)
    qs = [Question("choice", "Which?", [(f"label {i} of row {k}", "") for i in range(77)], [float(i == k) for i in range(77)]) for k in range(40)]
    e.train_mode(True)
    items = [e.item(f"message {k}", q, r) for k, q in enumerate(qs)]
    groups = e.batches(items, 1024)
    e.train_mode(False)
    assert sorted(i for g in groups for i in g) == list(range(40))
    assert all(len(g) == 1 or e.cost([items[i] for i in g]) <= 2048 for g in groups)
    n = [len(i.q.options) for i in items]
    assert set(n) == {8, 77} and all(sum(i.q.target) == 1 for i in items)


def test_recomputing_activations_keeps_the_gradients(bases, monkeypatch):
    from argparse import Namespace

    grads = []
    for on in (True, False):
        monkeypatch.setattr(al.Hybrid, "checkpointing", on)
        torch.manual_seed(0)
        e = al.Hybrid(bases["embedding"], "cpu")
        e.start(ROWS, Namespace(lr=1e-3))
        with torch.no_grad():
            torch.nn.init.eye_(e.net["dec"].tag_q.weight)
        e.train_mode(True)
        items = [e.item(x["state"], q) for x in ROWS for q in QS]
        y = torch.tensor([i.q.target + [0.0] * (3 - len(i.q.target)) for i in items])
        (decision_loss(e.logits(items), y, torch.tensor([al.TYPES.index(i.q.type) for i in items])).mean() + e.extra_loss()).backward()
        grads.append({n: p.grad.clone() for n, p in e.net.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) > 20
    assert all(torch.allclose(grads[0][n], g, atol=1e-5) for n, g in grads[1].items())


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


@pytest.mark.parametrize("kind", ["encoder", "decoder", "oumi"])
def test_it_learns(kind, bases):
    from argparse import Namespace

    m = al.KINDS[kind](bases[kind], "cpu")
    a = Namespace(lr=3e-3, rank=8)
    m.start(ROWS, a)
    opt = torch.optim.Adam(m.params(a))
    m.train_mode(True)
    # A frozen random network is a poor reader, so the adapter alone only has to learn one question
    items = [m.item(x["state"], q) for x in ROWS for q in (QS[:1] if kind == "decoder" else QS)]
    ty = torch.tensor([al.TYPES.index(i.q.type) for i in items])
    y = torch.tensor([i.q.target + [0.0] * (3 - len(i.q.target)) for i in items])
    seen = []
    for _ in range(150):
        loss = decision_loss(m.logits(items), y, ty).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen.append(loss.item())
    assert seen[-1] < 0.6 * seen[0]


def test_new_score_starts_at_zero_and_learns_at_once(bases):
    from argparse import Namespace

    e = al.Hybrid(bases["embedding"], "cpu")
    before = e.records(ROWS)
    e.start(ROWS, None)
    scale = [e.net.log_temp.exp()[al.TYPES.index(r["type"])].item() / 0.05 for r in before]
    for a, b, k in zip(e.records(ROWS), before, scale, strict=True):
        assert abs(a["z"] * k - b["z"]).max() < 1e-3  # still the stock ranking
    opt = torch.optim.Adam(e.params(Namespace(lr=1e-3)))
    e.train_mode(True)
    items = [e.item(x["state"], q) for x in ROWS for q in QS]
    ty = torch.tensor([al.TYPES.index(i.q.type) for i in items])
    y = torch.tensor([i.q.target + [0.0] * (3 - len(i.q.target)) for i in items])
    seen = []
    for _ in range(30):
        loss, drift = decision_loss(e.logits(items), y, ty).mean(), e.extra_loss()
        seen.append((loss.item(), drift.item(), e._share))
        opt.zero_grad()
        (loss + drift).backward()
        if not opt.state:
            assert e.net["dec"].tag_q.weight.grad.abs().max() > 0  # learning from the first step
        opt.step()
    assert seen[0][1] == pytest.approx(0, abs=1e-4) and seen[0][2] == 0
    assert seen[-1][0] < 0.8 * seen[0][0] and seen[-1][2] > 0.02


def test_a_model_saved_with_a_gate_still_loads(bases, tmp_path):
    """The published EmbeddingGemma 2 was trained by the earlier code, with a learned gate per type."""
    from safetensors.torch import load_file, save_file

    e = al.Hybrid(bases["embedding"], "cpu")
    e.save(tmp_path / "m")
    w = load_file(tmp_path / "m" / "model.safetensors")
    w["gate"] = torch.tensor([0.0, 0.0, 0.0])
    save_file(w, tmp_path / "m" / "model.safetensors")
    new = al.load_model(tmp_path / "m", "cpu")
    for a, b in zip(new.records(ROWS), e.records(ROWS), strict=True):  # gate closed: similarity only
        assert np.allclose(a["z"], b["z"], atol=1e-4)


def test_untrained_and_older_models_still_answer(bases, tmp_path):
    ask = {"x": {"type": "noul", "instructions": "ok?"}, "y": {"type": "choice", "instructions": "Which?", "criteria": ["red", "blue"]}}
    assert set(al.Letters(bases["decoder"], "cpu")("s", ask)["y"]) == {"red", "blue"}
    for cls in (al.Cloze, al.Blanks):
        cls(bases["encoder"], "cpu").save(tmp_path / cls.__name__)
        assert type(al.load_model(tmp_path / cls.__name__, "cpu")) is cls
    f = tmp_path / "Cloze" / "decision.json"  # as the first published ModernBERT was saved
    f.write_text(json.dumps({"kind": "encoder", "base": "b", "temperature": {t: 1.0 for t in al.TYPES}}))
    assert type(al.load_model(tmp_path / "Cloze", "cpu")) is al.Cloze


@pytest.mark.parametrize("kind", ["embedding", "encoder", "decoder"])
def test_all_questions_in_one_pass_give_the_same_answers(kind, bases, monkeypatch):
    """The state is read once and every question answered in the same forward pass, with the numbers
    each question would get on its own."""
    from argparse import Namespace

    m = al.KINDS[kind](bases[kind], "cpu")
    m.start(ROWS, Namespace(rank=8, lr=1e-3))
    with torch.no_grad():  # move away from the starting point, so every part takes part
        for n, p in m.net.named_parameters():
            if "lora_B" in n or "tag_q" in n:
                p.add_(0.05 * torch.randn_like(p))
    m.train_mode(False)
    state = "a state that is long enough to leave the sliding window behind, " * 4
    qs = [*QS, Question("choice", "And another?", [(f"o{i}", "with a note") for i in range(9)], [1.0] + [0.0] * 8)]
    core = {"embedding": lambda: m.net["dec"].backbone, "encoder": lambda: m.net.model, "decoder": lambda: m.w.net.base_model.model.model}[kind]()
    calls = []
    hook = core.register_forward_hook(lambda *a: calls.append(1))
    with torch.no_grad():
        z = m.together(state, qs)
        assert len(calls) == 1
        alone = [m.logits([m.item(state, q)])[0] for q in qs]
        less = m.together(state, qs[1:])
    hook.remove()
    for a, b in zip(z, alone, strict=True):
        assert torch.allclose(a, b[: len(a)], atol=2e-3 * max(1, b[: len(a)].abs().max().item()))
    for a, b in zip(z[1:], less, strict=True):  # one question never changes another's answer
        assert torch.allclose(a, b, atol=2e-3 * max(1, b.abs().max().item()))
    got = m(state, {"x": {"type": "noul", "instructions": "Is it red?"}, "y": {"type": "choice", "instructions": "Which?", "criteria": ["red", "blue"]}})
    assert got["x"].keys() == {"yes", "no"} and sum(got["y"].values()) == pytest.approx(1)
