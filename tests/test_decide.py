import json
import random
from pathlib import Path

import pytest
import torch

from gemma_decide import data, synth
from gemma_decide.cli import main
from gemma_decide.data import load
from gemma_decide.evaluate import ece, fit_temperatures
from gemma_decide.infer import Decider
from gemma_decide.model import NEG, DecisionModel, collate, decision_loss, tree_masks
from gemma_decide.prompt import LEVEL0, OPT0, TYPES, Encoder, Question, shuffled

from .tiny import make_tiny


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return make_tiny(tmp_path_factory.mktemp("base"))


@pytest.fixture(scope="module", params=["slot", "tag"])
def net(base, request):
    m, tok = DecisionModel.from_base(str(base), request.param)
    m.eval()
    if request.param == "slot":
        torch.nn.init.normal_(m.slot_out)
    return m, tok, Encoder(tok, m.vocab_size)


def ask(net, state, qs, tree=True):
    m, tok, enc = net
    s = enc.state(state)
    packed = [enc.pack(s, qs)] if tree else [enc.pack(s, [q]) for q in qs]
    ty = torch.tensor([TYPES.index(q.type) for q in qs])
    with torch.no_grad():
        return m(collate(packed, tok.pad_token_id), ty)


def long_example():
    r = random.Random(3)
    state, _ = synth.inbox(r)
    qs = [q for _ in range(3) for q in synth.inbox(r)[1][:2]] + synth.arithmetic(r)[1]
    return state, qs


def test_tree_equals_separate_sequences(net):
    """Also covers padding: the separate sequences have different lengths. The state is far
    longer than the sliding window, so local attention is exercised too."""
    state, qs = long_example()
    assert len(net[2].state(state)) > 4 * net[0].config.sliding_window
    a, b = ask(net, state, qs), ask(net, state, qs, tree=False)
    assert torch.allclose(a, b, atol=1e-4)
    real = a[a > NEG / 2]
    assert real.std() > 1e-3  # the comparison is not between constants


def test_questions_do_not_affect_each_other(net):
    state, qs = long_example()
    assert torch.allclose(ask(net, state, qs[:1])[0, :4], ask(net, state, qs[:1] + qs[3:])[0, :4], atol=1e-4)


def test_answer_depends_on_the_state(net):
    _, qs = long_example()
    assert not torch.allclose(ask(net, "alpha", qs[:1]), ask(net, "omega and more", qs[:1]), atol=1e-4)


def test_masks_by_hand():
    branch = torch.tensor([[0, 0, 1, 1, 2, -1]])
    pos = torch.tensor([[0, 1, 2, 3, 2, 0]])
    m = tree_masks(branch, pos, window=1)
    assert m["full_attention"][0, 0].int().tolist() == [
        [1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0],  # the state never sees a question
        [1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0],  # bidirectional inside a branch
        [1, 1, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1],
    ]
    # question 2 starts at position 2, right next to the state despite its packed index
    assert m["sliding_attention"][0, 0, 4].int().tolist() == [0, 1, 0, 0, 1, 0]


def test_state_text_cannot_forge_reserved_tokens(net):
    _, tok, enc = net
    ids = enc.state("<opt_0> <bos> <eos> <pad>")
    assert ids.count(tok.bos_token_id) == 1 and tok.eos_token_id not in ids and tok.pad_token_id not in ids
    assert max(ids) < enc.vocab_size


def test_tag_follows_option_and_levels_keep_their_token(net):
    enc = net[2]
    q = Question("score", "rate", [("low", ""), ("mid", ""), ("high", "")], [0, 0, 1])
    ids, tags = enc.question(q, [2, 1, 0])
    assert [ids[t] - enc.vocab_size for t in tags] == [LEVEL0, LEVEL0 + 1, LEVEL0 + 2]
    assert tags[2] < tags[1] < tags[0]  # shown high to low
    assert enc.tok.decode(ids[: tags[2]]).strip().endswith("high")


def test_shuffle_keeps_the_target_with_its_option():
    q = Question("choice", "?", [(str(i), "") for i in range(9)], [float(i == 4) for i in range(9)])
    firsts = set()
    for s in range(50):
        z, _ = shuffled(q, random.Random(s))
        i = z.target.index(1.0)
        assert z.options[i][0] == "4"
        firsts.add(i)
    assert len(firsts) > 5


def test_255_options_and_limits(net):
    q = Question("choice", "?", [(str(i), "") for i in range(255)])
    assert q.slots()[-1] == OPT0 + 254
    assert ask(net, "s", [q]).shape == (1, 255)
    with pytest.raises(ValueError):
        Question("choice", "?", [("x", "")] * 256)
    with pytest.raises(ValueError):
        Question("score", "?", [("x", "")] * 11)
    with pytest.raises(ValueError):
        Encoder(net[1], net[0].vocab_size, max_path=20).pack(list(range(30)), [q])


def test_loss_near_miss_costs_less():
    y = torch.tensor([[0, 0, 0, 0, 1.0]] * 2)
    z = torch.zeros(2, 5)
    z[0, 3] = z[1, 0] = 5.0
    near, far = decision_loss(z, y, torch.tensor([2, 2]))
    ce_near, ce_far = decision_loss(z, y, torch.tensor([0, 0]))
    assert near < far and torch.isclose(ce_near, ce_far)


def test_loss_is_lowest_at_the_true_odds():
    y = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    at = lambda p: decision_loss(torch.tensor([p + [1e-9]]).log(), y, torch.tensor([0])).item()
    assert at([0.5, 0.3, 0.2]) < min(at([0.9, 0.05, 0.05]), at([0.34, 0.33, 0.33]))


def test_temperature_recovers_a_known_value():
    import numpy as np

    r = np.random.default_rng(0)
    recs = []
    for _ in range(4000):
        z = r.normal(size=4) * 1.5
        p = np.exp(z) / np.exp(z).sum()
        recs.append({"task": "t", "type": "choice", "z": z * 2.5, "y": np.eye(4)[r.choice(4, p=p)]})
    assert abs(fit_temperatures(recs)["choice"] - 2.5) < 0.2
    assert ece([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0)


def test_synthetic_targets_are_valid_and_every_family_varies():
    r = random.Random(0)
    for name, fn in {**synth.TRAIN, **synth.TRAIN_V2, **synth.HELD_OUT}.items():
        got = [fn(r) for _ in range(300)]  # Question validates each target
        assert len({data._key(s) for s, _ in got}) > 200, name


def test_loads_a_checkpoint_that_has_a_vision_tower(tmp_path):
    p = make_tiny(tmp_path / "v", towers=True)
    m, _ = DecisionModel.from_base(str(p))
    assert not any("vision" in n for n, _ in m.named_parameters())


@pytest.mark.parametrize("readout", ["slot", "tag"])
def test_pipeline(base, tmp_path, readout):
    d, run = str(tmp_path / "d"), str(tmp_path / "r")
    main(["data", "--out", d, "--offline", "--synth-per-family", "60"])
    split = {s: {data._key(x["state"]) for x in data.load(f"{d}/{s}.jsonl")} for s in ("train", "calib", "test", "transfer")}
    names = list(split)
    assert not any(split[a] & split[b] for i, a in enumerate(names) for b in names[i + 1 :])
    common = ["--data", d, "--out", run, "--base", str(base), "--readout", readout, "--batch-tokens", "1000", "--accum", "2", *(["--checkpointing"] if readout == "tag" else []), "--device", "cpu", "--val-rows", "20", "--eval-every", "3"]
    main(["train", *common, "--steps", "3"])
    main(["train", *common, "--steps", "6", "--resume"])
    main(["calibrate", f"{run}/best", "--data", d, "--device", "cpu"])
    main(["eval", f"{run}/best", "--data", d, "--limit", "40", "--device", "cpu", "--json", str(tmp_path / "e.json")])
    main(["eval", "baseline", "--base", str(base), "--data", d, "--limit", "40", "--device", "cpu"])
    main(["bench", f"{run}/best", "--state-tokens", "200", "--repeats", "1", "--device", "cpu"])
    assert set(json.loads((tmp_path / "e.json").read_text())) == {"test", "transfer"}

    dec = Decider(f"{run}/best", "cpu")
    qs = {
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "payments", "legal": "contracts"}},
        "urgent": {"type": "noul", "instructions": "Is it urgent?"},
        "mood": {"type": "score", "instructions": "How happy?", "criteria": ["angry", "fine", "happy"]},
    }
    a, b = dec({"text": "My payouts failed."}, qs), dec({"text": "My payouts failed."}, qs, tree=False)
    assert sum(a["answers"]["team"]["probabilities"].values()) == pytest.approx(1)
    assert a["answers"]["urgent"]["probability"] == pytest.approx(b["answers"]["urgent"]["probability"], abs=1e-4)
    assert 1 <= a["answers"]["mood"]["expected_level"] <= 3
    assert a["input_tokens"] < b["input_tokens"]


def test_server(base, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from gemma_decide.server import create_app

    m, tok = DecisionModel.from_base(str(base))
    m.save(tmp_path, tok, {"temperature": {t: 1.0 for t in TYPES}})
    c = TestClient(create_app(str(tmp_path), "cpu"))
    ok = c.post("/decide", json={"state": "hi", "questions": {"q": {"type": "noul", "instructions": "ok?"}}})
    assert ok.status_code == 200 and 0 <= ok.json()["answers"]["q"]["probability"] <= 1
    assert c.post("/decide", json={"state": "hi", "questions": {"q": {"type": "choice", "instructions": "ok?"}}}).status_code == 422


def test_accumulation_matches_one_big_batch(net):
    """Summed micro-batch gradients equal the gradient of the full batch."""
    m, tok, enc = net
    r = random.Random(1)
    rows = [synth.order_record(r) for _ in range(4)]
    n_q = sum(len(q) for _, q in rows)

    def grads(groups):
        m.zero_grad()
        for g in groups:
            y = [q.target for _, qs in g for q in qs]
            k = max(map(len, y))
            z = m(collate([enc.pack(enc.state(s), qs) for s, qs in g], tok.pad_token_id), t := torch.tensor([TYPES.index(q.type) for _, qs in g for q in qs]))
            (decision_loss(z, torch.tensor([v + [0.0] * (k - len(v)) for v in y]), t).sum() / n_q).backward()
        return m.slot_in.grad.clone()

    a, b = grads([rows]), grads([rows[:2], rows[2:]])
    assert a.abs().max() > 0 and torch.allclose(a, b, atol=1e-5)


def test_evaluation_answers_are_not_tied_to_a_position(tmp_path):
    main(["data", "--out", str(tmp_path), "--offline", "--synth-per-family", "50"])
    for x in ("synth_units", "synth_arithmetic"):
        at = [q.target.index(1.0) for r in data.load(tmp_path / "test.jsonl") if r["task"] == x for q in r["questions"] if q.type == "choice"]
        assert max(at.count(i) for i in set(at)) < 0.4 * len(at), x


def test_cloud_pipeline_survives_an_interruption(base, tmp_path, monkeypatch):
    pytest.importorskip("modal")
    import huggingface_hub

    import modal_train

    pushed = {}

    class Hub:
        def whoami(self):
            return {"name": "me"}

        def create_repo(self, repo_id, **k):
            return huggingface_hub.RepoUrl(f"https://huggingface.co/me/{repo_id}")

        def upload_folder(self, repo_id, folder_path, commit_message):
            from pathlib import Path

            pushed[repo_id] = {str(p.relative_to(folder_path)) for p in Path(folder_path).rglob("*") if p.is_file()}

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    small = ["--batch-tokens", 1000, "--accum", 1, "--eval-every", 2, "--val-rows", 20, "--device", "cpu"]
    go = lambda: modal_train.pipeline(tmp_path, "x", "v1", 6, "tag", True, str(base), small, ["--offline", "--synth-per-family", "40"])

    real = modal_train.cli

    def dies_during_training(*a):
        if a[0] == "train":
            a = [*a, "--steps", 3]
            real(*a)
            # stopped between the two renames of the final save
            (tmp_path / "runs/v1/last").rename(tmp_path / "runs/v1/last.old")
            raise RuntimeError("preempted")
        real(*a)

    monkeypatch.setattr(modal_train, "cli", dies_during_training)
    with pytest.raises(RuntimeError, match="preempted"):
        go()
    assert not pushed
    monkeypatch.setattr(modal_train, "cli", real)
    go()
    assert {"model.safetensors", "decision.json", "README.md", "report.json", "jevbench.json"} <= pushed["me/x"]
    steps = [json.loads(l)["step"] for l in (tmp_path / "runs/v1/log.jsonl").read_text().splitlines()]
    assert min(steps) < 4 < max(steps) == 6 and steps == sorted(steps)  # continued, not restarted


def test_jevbench_items_and_scoring(net, tmp_path):
    from gemma_decide import jevbench as jb

    try:
        rows = jb.load_items(tmp_path)
    except OSError:
        pytest.skip("no network")
    raw = {r["id"]: r for f, _ in jb.TIERS.values() for r in map(json.loads, open(tmp_path / f))}
    assert len(rows) == len(raw) == 231
    for x in rows:  # the option we call correct is the one the benchmark calls correct
        q, r = x["questions"][0], raw[x["id"]]
        name, desc = q.options[q.target.index(1.0)]
        want = r["question"]["criteria"][r["expected"]] if q.type == "score" else r["expected"]
        assert name == want
        if q.type == "choice":
            assert desc == r["question"]["criteria"][name]
    m, tok, enc = net
    small = sorted(rows, key=lambda x: len(str(x["state"])))[:12] + [x for x in rows if x["questions"][0].type == "score"][:2]
    rep = jb.evaluate_items(m, enc, tok.pad_token_id, small, torch.device("cpu"), {})
    assert rep["all"]["n"] == 14 == len(rep["items"])
    assert sum(i["correct"] for i in rep["items"].values()) == pytest.approx(rep["all"]["acc"] * 14)
    tight = Encoder(tok, m.vocab_size, max_path=100)
    rep = jb.evaluate_items(m, tight, tok.pad_token_id, rows[-1:], torch.device("cpu"), {})
    assert rep["too_long"] == [rows[-1]["id"]] and rep["all"]["acc"] == 0
    (tmp_path / "easy.jsonl").write_text("{}")
    with pytest.raises(RuntimeError, match="pinned"):
        jb.load_items(tmp_path)


def test_every_reserved_token_gets_trained(net):
    m, tok, enc = net
    r = random.Random(0)
    used = set()
    for _ in range(400):
        for fn in (synth.many_options, synth.scale):
            for q in fn(r)[1]:
                z, order = shuffled(q, r, spread=0.5)
                assert len(set(z.slots())) == len(z.options)
                ids, tags = enc.question(z, order)
                assert [ids[t] - enc.vocab_size for t in tags] == z.slots()
                used.update(z.slots())
    assert used == set(range(LEVEL0, OPT0 + 255))


def test_descriptions_keep_the_answer():
    r = random.Random(0)
    names = list(data.DESCRIPTIONS["ag_news"])
    kinds = set()
    for _ in range(200):
        q = Question("choice", "?", [(n, "") for n in names], [0, 0, 1, 0])
        z = data.describe(q, "ag_news", r)
        name, desc = z.options[z.target.index(1)]
        kinds.add((name == "business", bool(desc)))
        assert name == "business" or desc == data.DESCRIPTIONS["ag_news"]["business"]
    assert kinds == {(True, False), (True, True), (False, True)}
    plain = [data.describe(Question("choice", "?", [("a b", ""), ("c d", "")], [1, 0]), "banking77", r) for _ in range(2000)]
    assert 0.1 < sum(q.options[0][0] != "a b" for q in plain) / 2000 < 0.2


def test_stock_scores(base, tmp_path, capsys):
    from gemma_decide import stock

    emb = stock.Embedder(str(base), "cpu", budget=300)
    texts = ["a", "a much longer text about a marble and a bag " * 3, "ticket 12"]
    emb.add(texts)
    for t in texts:  # batching and padding do not change an embedding
        one = stock.Embedder(str(base), "cpu")
        one.add([t])
        assert abs(one.cache[t] - emb.cache[t]).max() < 1e-5
        assert (one.cache[t] ** 2).sum() == pytest.approx(1)

    q = Question("choice", "Which team?", [("billing", "payments"), ("legal", "")], [1, 0])
    s, opts = stock.texts_for("STATE", q, "state")
    assert "Which team?" not in s and opts[0].endswith("billing: payments")
    assert "STATE\nWhich team?" in stock.texts_for("STATE", q, "state+question")[0]

    g = stock.guesses([{"task": "t", "questions": [Question("noul", "?", target=[float(i < 1), float(i >= 1)])]} for i in range(4)])
    assert g["t / noul"] == {"random": 0.5, "constant": 0.75}

    import numpy as np

    r = np.random.default_rng(0)
    recs = [{"task": "t", "type": "choice", "z": 0.001 * np.array([1.0, 0.0]), "y": np.eye(2)[int(r.random() > 0.8)]} for _ in range(4000)]
    p = 1 / (1 + np.exp(-0.001 / stock.fit(recs)["choice"]))
    assert p == pytest.approx(0.8, abs=0.03)  # tiny gaps still become honest probabilities

    d = str(tmp_path / "d")
    main(["data", "--out", d, "--offline", "--synth-per-family", "30"])
    args = ["stock", "--data", d, "--runs", str(tmp_path / "runs"), "--base", str(base), "--device", "cpu", "--limit", "60"]
    main(args)
    run = tmp_path / "runs" / "v9" / "best"
    run.mkdir(parents=True)
    res = json.loads((tmp_path / "d" / "stock.json").read_text())
    m = res["modes"]["state"]
    (run / "report.json").write_text(json.dumps({s: m[s] for s in ("test", "transfer")}))
    (run / "jevbench.json").write_text(json.dumps({"all": m["jevbench"]["all"], "tier": {t: m["jevbench"][t] for t in ("easy", "standard", "hard")}}))
    capsys.readouterr()
    main(args)  # the saved scores are reused and the finished run joins the table
    out = capsys.readouterr().out
    assert "v9" in out and "done" not in out and "mean, all" in out


def test_jevbench_items_in_training_data_are_refused(tmp_path):
    from gemma_decide import jevbench as jb

    rows = [{"state": "Where is  my package?"}]
    ok = json.dumps({"state": "something else"}) + "\n"
    (tmp_path / "train.jsonl").write_text(ok)
    jb.check_unseen(rows, tmp_path)
    (tmp_path / "calib.jsonl").write_text(ok + json.dumps({"state": "where is my package?"}) + "\n")
    with pytest.raises(RuntimeError, match="JevBench items"):
        jb.check_unseen(rows, tmp_path)


def test_decoder_reads_the_right_letters(base, tmp_path):
    from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig

    from gemma_decide.decoder import LETTERS, Decoder, pick, prompt_for

    tok = AutoTokenizer.from_pretrained(str(base))
    tok.add_tokens(LETTERS)
    tok.chat_template = "{{ bos_token }}{% for m in messages %}U {{ m['content'] }}{% endfor %}{% if add_generation_prompt %} M {% endif %}"
    cfg = Gemma4TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=16, vocab_size_per_layer_input=len(tok), hidden_size_per_layer_input=8, num_kv_shared_layers=0,
                           layer_types=["sliding_attention", "full_attention"], pad_token_id=0)
    torch.manual_seed(0)
    Gemma4ForCausalLM(cfg).save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    m = Decoder(str(tmp_path / "m"), "cpu")
    assert [m.tok.decode([i]) for i in m.letters] == LETTERS
    q = Question("score", "how?", [("low", "under 5"), ("high", "")], [0, 1])
    p = prompt_for("STATE", q)
    assert "A. low: under 5\nB. high" in p and p.startswith("STATE")
    ids = m.tok(m.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), add_special_tokens=False, return_tensors="pt")["input_ids"]
    full = m.net(input_ids=ids).logits[0, -1]
    assert m.logits("STATE", q) == pytest.approx(full[m.letters[:2]].detach().numpy(), abs=1e-4)
    big = Question("choice", "?", [(str(i), "") for i in range(27)], [1.0] + [0.0] * 26)
    assert len(pick([{"task": "t", "state": "s", "questions": [q, big]}], 5)[0]["questions"]) == 1
    d = str(tmp_path / "d")
    main(["data", "--out", d, "--offline", "--synth-per-family", "20"])
    main(["decoder", "--model", str(tmp_path / "m"), "--data", d, "--per-task", "2", "--calib-per-task", "2", "--device", "cpu"])
    assert set(json.loads((tmp_path / "d" / "decoder-m.json").read_text())["jevbench"]) == {"all", "easy", "standard", "hard"}


# ---- networks that already predict words ----------------------------------------------------------------
def _word_base(kind, base, path):
    from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig, ModernBertConfig, ModernBertForMaskedLM

    tok = AutoTokenizer.from_pretrained(str(base))
    torch.manual_seed(0)
    if kind == "encoder":
        tok.add_special_tokens({"cls_token": "[CLS]", "sep_token": "[SEP]", "mask_token": "[MASK]"})
        cfg = ModernBertConfig(vocab_size=len(tok) + 700, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2,
                               pad_token_id=tok.pad_token_id, max_position_embeddings=8192)
        ModernBertForMaskedLM(cfg).save_pretrained(path)
    else:
        tok.chat_template = "{{ bos_token }}{% for m in messages %}U {{ m['content'] }}{% endfor %}{% if add_generation_prompt %} M {% endif %}"
        n = len(tok) + 700
        cfg = Gemma4TextConfig(vocab_size=n, hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=16, vocab_size_per_layer_input=n, hidden_size_per_layer_input=8, num_kv_shared_layers=2, sliding_window=16,
                               layer_types=["sliding_attention", "full_attention"] * 3, pad_token_id=0)
        Gemma4ForCausalLM(cfg).save_pretrained(path)
    up = [chr(65 + i) for i in range(26)]
    # A leading space is part of this toy tokenizer's words, so labels are added in both spellings
    tok.add_tokens([p + c for p in ("", " ") for c in up + [a + b for a in up[:10] for b in up]])
    tok.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module", params=["encoder", "decoder"])
def word(request, base, tmp_path_factory):
    from gemma_decide.words import WordModel

    path = _word_base(request.param, base, tmp_path_factory.mktemp("w") / request.param)
    return WordModel(request.param, path, "cpu")


def test_words_padding_does_not_change_answers(word):
    q = Question("choice", "Which one?", [("red", ""), ("blue", "like the sky"), ("green", "")])
    a = word.encode("short", q)
    b = word.encode("a much longer state, so that the first one gets padded " * 4, q)
    both = word.logits([a, b]).detach()
    assert torch.allclose(both[0], word.logits([a])[0].detach(), atol=1e-4)
    assert torch.allclose(both[1], word.logits([b])[0].detach(), atol=1e-4)
    # And the score is the plain network's own score for that label at the answer position
    ids = torch.tensor([a[0]])
    full = word.net(input_ids=ids).logits[0, -2 if word.kind == "encoder" else -1]
    assert torch.allclose(both[0], full[word.labels[:3]].detach(), atol=1e-4)


def test_words_labels_follow_the_shuffle(word):
    q = Question("choice", "Which?", [("red", ""), ("blue", ""), ("green", "")])
    _, at = word.encode("s", q, [2, 0, 1])
    text = word.content("s", q, [2, 0, 1])
    for (name, _), k in zip(q.options, at):
        assert f"{word.names[k]}. {name}" in text
    assert len(word.names) == 255 and len(set(word.labels.tolist())) == 255
    if word.kind == "encoder":  # a mask typed by a user must not become a second blank
        ids, _ = word.encode("[MASK] [MASK]", q)
        assert ids.count(word.tok.mask_token_id) == 1


def few_items(monkeypatch):
    """The four shortest JevBench items of each tier: long ones are slow without a GPU."""
    from gemma_decide import jevbench as jb
    from gemma_decide import words as w

    def few(folder):
        rows = sorted(jb.load_items(folder), key=lambda x: len(str(x["state"])))
        return [x for t in jb.TIERS for x in [r for r in rows if r["task"] == t][:4]]

    monkeypatch.setattr(w, "load_items", few)


@pytest.mark.parametrize("kind", ["encoder", "decoder"])
def test_words_before_train_resume_after(kind, base, tmp_path, monkeypatch, capsys):
    from gemma_decide import words as w

    few_items(monkeypatch)
    path = _word_base(kind, base, tmp_path / "m")
    d, o = str(tmp_path / "d"), tmp_path / "o"
    main(["data", "--out", d, "--offline", "--synth-per-family", "20"])
    cmd = ["words", "--kind", kind, "--base", path, "--data", d, "--out", str(o), "--steps", "36", "--minutes", "60", "--batch-tokens", "1024",
           "--accum", "1", "--per-task", "3", "--calib-per-task", "3", "--device", "cpu", "--lr", "1e-3"]
    # The machine is taken away right after the first save
    real, saves = w.write, []

    def stop(obj, p):
        real(obj, p)
        saves.append(p.name)
        if p.name == "trainer.pt" and saves.count("trainer.pt") == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(w, "write", stop)
    with pytest.raises(KeyboardInterrupt):
        main(cmd)
    before = (o / "before.json").read_text()
    main(cmd)
    text = capsys.readouterr().out
    assert "resumed at step" in text and "BEFORE AND AFTER" in text and "same base" in text
    assert (o / "before.json").read_text() == before
    rep = json.loads((o / "report.json").read_text())
    assert set(rep["trained"]["jevbench"]) == {"all", "easy", "standard", "hard"} and len(rep["trained"]["right"]) == 12
    # Weights moved, and the saved model gives the trained answers
    q = {"u": {"type": "noul", "instructions": "Is this urgent?"}}
    new, old = w.WordModel.load(o / "final", "cpu"), w.WordModel(kind, path, "cpu")
    assert abs(new("hello", q)["u"]["yes"] - old("hello", q)["u"]["yes"]) > 1e-4
    rows = load(Path(d) / "calib.jsonl")
    assert w.measure(new.records, Path(d), 3, 3)["jevbench"]["all"]["nll"] == pytest.approx(rep["trained"]["jevbench"]["all"]["nll"], abs=1e-3)


def test_words_gradients_match_the_plain_network(word):
    """Padding, packing and Gemma 4's one-position shortcut must not change what is learned."""
    net, q = word.net, Question("choice", "Which?", [("red", ""), ("blue", ""), ("green", "")])
    items = [word.encode("sky", q), word.encode("grass and more", q)]
    y, ty = torch.tensor([[0, 1.0, 0], [0, 0, 1.0]]), torch.zeros(2, dtype=torch.long)
    at = -2 if word.kind == "encoder" else -1
    grads = []
    for plain in (False, True):
        net.zero_grad()
        z = torch.stack([net(input_ids=torch.tensor([i])).logits[0, at][word.labels[:3]] for i, _ in items]) if plain else word.logits(items)
        decision_loss(z, y, ty).mean().backward()
        grads.append({n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    net.zero_grad(set_to_none=True)
    assert grads[0].keys() == grads[1].keys() and max(g.abs().max() for g in grads[1].values()) > 1e-3
    for n, g in grads[1].items():
        assert torch.allclose(grads[0][n], g, atol=1e-3, rtol=1e-2), n


def test_decoder_with_an_image_tower_keeps_only_text(base, tmp_path):
    from transformers import AutoTokenizer, Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration

    from gemma_decide.words import WordModel

    text = Gemma4ForCausalLM.from_pretrained(_word_base("decoder", base, tmp_path / "t"))
    small = dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    full = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text.config.to_dict(), vision_config={"model_type": "gemma4_vision", **small}, audio_config=None))
    full.model.language_model.load_state_dict(text.model.state_dict())
    full.tie_weights()
    full.save_pretrained(tmp_path / "f")
    AutoTokenizer.from_pretrained(tmp_path / "t").save_pretrained(tmp_path / "f")
    a, b = WordModel("decoder", str(tmp_path / "f"), "cpu"), WordModel("decoder", str(tmp_path / "t"), "cpu")
    q = {"u": {"type": "noul", "instructions": "ok?"}}
    assert type(a.net) is Gemma4ForCausalLM and not any("vision" in n for n, _ in a.net.named_parameters())
    assert a("hello", q)["u"]["yes"] == pytest.approx(b("hello", q)["u"]["yes"], abs=1e-5)


def test_average_with_stock(base, tmp_path, monkeypatch, capsys):
    from gemma_decide.average import blend, ordered

    few_items(monkeypatch)
    d, o = str(tmp_path / "d"), tmp_path / "o"
    main(["data", "--out", d, "--offline", "--synth-per-family", "20"])
    stock, tok = DecisionModel.from_base(str(base), "tag")
    trained, _ = DecisionModel.from_base(str(base), "tag")
    with torch.no_grad():
        for n, p in trained.named_parameters():
            if "embed_tokens" not in n:
                p.add_(0.05 * torch.randn_like(p))
    trained.save(tmp_path / "t", tok, {"temperature": {t: 1.0 for t in TYPES}})
    main(["average", str(tmp_path / "t"), "--base", str(base), "--data", d, "--out", str(o), "--per-task", "3", "--calib-per-task", "3", "--device", "cpu"])
    text = capsys.readouterr().out
    assert "GLiNER2.5 multi" in text and "Jev 1.13" not in text and "Gemma 4" not in text
    mixed, _, meta = DecisionModel.load(o / "final")
    s, t, m = stock.state_dict(), trained.state_dict(), mixed.state_dict()
    both = meta["readout_parts"] != "readout as trained"
    for k in m:
        want = (s[k] + t[k]) / 2 if both or k.startswith("backbone.") else t[k]
        assert torch.allclose(m[k], want, atol=1e-6), k
    assert all(torch.equal(v, s[k]) for k, v in blend(s, t, 0.0, True).items())
    rep = json.loads((o / "report.json").read_text())
    assert "jevbench" not in rep["mix 0.25"] and len(rep["averaged"]["right"]) == 12
    # Records come back in the order of the rows, whatever their length
    rows = load(Path(d) / "calib.jsonl")[:12]
    recs = ordered(mixed.eval(), Encoder(tok, mixed.vocab_size), tok.pad_token_id, torch.device("cpu"))(rows)
    assert [r["task"] for r in recs] == [x["task"] for x in rows for _ in x["questions"]]
    assert all((r["y"] == q.target).all() for r, q in zip(recs, [q for x in rows for q in x["questions"]]))


def test_sign_test():
    from gemma_decide.words import sign_test

    assert sign_test([True, False, False], [True, True, False]) == (1, 0, 1.0)
    assert sign_test([False] * 10, [True] * 10)[2] == pytest.approx(2 / 1024)
