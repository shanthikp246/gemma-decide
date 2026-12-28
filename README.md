# gemma-decide

Three small decision models, each measured before and after training.

A decision model does not write text. You give it a **state** (a ticket, an email, a JSON record) and **questions** with fixed options,
and it returns a probability for every option. [Jev](https://typesafe.ai) by TypeSafe AI made the idea popular in September 2026.

```python
from gemma_decide.aligned import load_model

decide = load_model("runs/aligned/final")          # a folder, or a Hugging Face repo id
decide("My payouts failed for three days.", {
    "team":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Payments, invoices and payouts", "legal": "Contracts and disputes"}},
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "mood":   {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
})
```

All questions are answered in **one forward pass**. The state is read once and every question is a branch that sees the state and itself, so
adding a question never changes another one's answer. (Oumi's post calls this tree batching.)

`choice` picks one of up to 255 options, `noul` is yes or no, and `score` is a scale of 2 to 10 levels, listed from lowest to highest.

## The three models

Each one is trained starting from the way its stock version already answers. Before training, EmbeddingGemma 2 and Gemma 4 E2B are exactly the
stock model. ModernBERT-large is not: the stock model does best when asked about one option at a time, and we ask about all of them in one pass.

| Model | How the stock model answers | What training changes |
|---|---|---|
| [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364), 270M encoder | Turns the state and each option into vectors. The closest option wins. | Pulls each state toward its right option. A penalty keeps the vectors close to the stock model's. |
| [ModernBERT-large](https://arxiv.org/abs/2412.13663), 395M encoder | Fills in blanks. Asked about one option at a time, the score is "yes" minus "no" at the blank. | Every option gets its own blank ("Right answer, yes or no? [MASK]") and one pass fills them all. Same two words, no new parts. |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it), decoder of about 2B | Predicts the next word: options are listed as A, B, C and it picks a letter. | A LoRA adapter in every layer that starts at zero. Where the stock model was already right, a penalty keeps its answer. |

EmbeddingGemma 2 also had a second score, read at new option tokens, behind a gate that started at 0. The gate stayed near 0 for the whole
run, so that score played no real part in the results below. The code now starts the score itself at zero, which lets it learn from the
first step. We trained that version too, and the model still ignored the score (see [What was tried first](#what-was-tried-first)).

### Prompts, and what happens to the placeholder tokens

The same request for each model: one state, a choice ("Which team should handle this?") and a yes/no question ("Is this urgent?"). Each input
goes through the model once. A mask keeps the questions from seeing each other, and each question's positions continue from the end of the state.

**EmbeddingGemma 2.** Six separate texts, masked from each other:

```
task: classification | query: My payouts failed for three days.
task: classification | query: billing
task: classification | query: legal
task: classification | query: sales
task: classification | query: Is this urgent? yes
task: classification | query: Is this urgent? no
```

There is no placeholder that holds the answer: each text becomes one vector, the average over its tokens. The word embedding table is frozen;
the layers above it are trained, which moves the averages. For `choice` and `score` this score **does not read the question**, only the state and
the options. A second score does read it, at 268 new tokens whose embeddings are trained, but in the published model it plays no real part
(see above).

**ModernBERT-large.** The state, then each question with its own blanks:

```
[CLS]My payouts failed for three days.

    Question: Which team should handle this?                <- branch 1
    Option: billing. Right answer, yes or no?[MASK]
    Option: legal. Right answer, yes or no?[MASK]
    Option: sales. Right answer, yes or no?[MASK]
    [SEP]

    Question: Is this urgent?                               <- branch 2
    Answer, yes or no?[MASK][SEP]
```

`[MASK]` is a token the model already has. Every copy starts from the same embedding and ends with its own vector, where the answer is read. The
whole embedding table is trained and is shared with the output layer, so the rows of `[MASK]`, "yes" and "no" all move. The gradient at each
blank is the option's probability minus its label: too low, and the step pulls "yes" toward that blank's vector and pushes "no" away.

**Gemma 4 E2B.** Gemma's own chat format, with everything after the state repeated per question:

```
<bos><|turn>user
My payouts failed for three days.

    Question: Which team should handle this?                <- branch 1
    A. billing
    B. legal
    C. sales

    Reply with only the letter of the best answer.<turn|>
    <|turn>model                                            <- answer 1 is read after this line

    Question: Is this urgent?                               <- branch 2
    A. yes
    B. no

    Reply with only the letter of the best answer.<turn|>
    <|turn>model                                            <- answer 2 is read after this line
```

Nothing is inserted for the answer. It is read at the last token of each branch, the line break after `model`. That token's embedding is frozen,
and so are the letters' and every other original weight. The LoRA adapter changes the vector the layers compute at that position until it lines
up with the right letter. After Z, the labels are two-letter codes that are one token each.

(The indents only show the branches; they are not in the input.)

Several ideas come from Oumi's [How to Build a Decision Model Like Jev](https://oumi.ai/blog/how-to-build-a-decision-model-like-jev), and
all three models use them: cross-entropy over the options, a ranked penalty for scores, probabilities as labels where the truth is
uncertain, shuffled options, and one temperature per question type.

The code is in [`gemma_decide/aligned.py`](gemma_decide/aligned.py).

## Results

| Accuracy | EmbeddingGemma 2 stock | trained | ModernBERT-large stock | trained | Gemma 4 E2B stock | trained |
|---|---|---|---|---|---|---|
| Trained datasets, unseen rows | 0.451 | **0.703** | 0.413 | **0.860** | 0.673 | **0.873** |
| Datasets never trained on | 0.489 | **0.545** | 0.424 | **0.529** | 0.688 | **0.808** |
| JevBench, 231 public items | 0.584 | 0.584 | 0.485 | 0.571 | 0.654 | 0.671 |
| JevBench items fixed / broken by training | | 25 / 25 | | 70 / 50 | | 25 / 21 |
| Sign test on those items | | p = 1.00 | | p = 0.08 | | p = 0.66 |
| Calibration error, datasets never trained on | 0.097 | 0.175 | 0.107 | 0.270 | 0.101 | 0.103 |

All three got better on our own test sets, including datasets they never trained on. On JevBench, EmbeddingGemma 2 and Gemma 4 E2B stayed
level. ModernBERT-large gained, but the gain could still be chance. EmbeddingGemma 2 and ModernBERT-large became less well calibrated on new
datasets, so refit the temperature on your own data before relying on their probabilities.

ModernBERT-large answers in one pass. Its stock scores above come from asking about one option at a time, which is the stronger way to use
the stock model. In one pass, the untrained model scores only 0.351 on JevBench, 0.351 on the trained datasets and 0.289 on the new ones.

### Oumi's full recipe on Gemma 4 E2B

The recipe replaces the letters with new tokens placed after each option. We trained that version too:

| Accuracy | Stock | Oumi's recipe before training | Oumi's recipe trained | Letters trained |
|---|---|---|---|---|
| Trained datasets, unseen rows | 0.673 | 0.601 | 0.872 | 0.873 |
| Datasets never trained on | 0.688 | 0.570 | 0.819 | 0.808 |
| JevBench | 0.654 | 0.563 | 0.675 | 0.671 |

It started below the stock model and finished level with the letters. We kept the letters because they need no new tokens and start exactly
at stock, not because they scored better. To train it yourself, use `--kind oumi`.

**Compare each model only with its own stock version and with models of about its size.** Bigger models usually score higher whatever the
recipe. These are published JevBench results on the same 231 items, where the margin is about 0.06:

| About 270M | | About 400M | | About 2B | |
|---|---|---|---|---|---|
| GLiNER2.5 base, 194M | 0.580 | jeff, 576M | 0.628 | system-one-open (also Gemma 4 E2B) | 0.732 |
| GLiNER2.5 multi, 287M | 0.489 | Laya, 421M (also ModernBERT-large) | 0.584 | decider-2b | 0.710 |
| | | OpenDecision (also ModernBERT-large) | 0.532 | Open-Jev 2B | 0.645 |
| | | open-jev, DeBERTa-v3-large | 0.524 | smalljev, MiniCPM5-2B | 0.606 |

### What the best public model of each size does differently

These are our readings of the published recipes. We have not tested which difference matters.

| | JevBench | Ours | Main differences | What we would try next |
|---|---|---|---|---|
| GLiNER2.5 base, 194M | 0.580 | 0.584 | Reads the question, labels and text together. Trained on data generated by an AI agent; the amount is not published | Training examples where the same state and options get different questions and different answers |
| jeff (GLiFormer), 576M | 0.628 | 0.571 | 1.4M examples of many task types, then 0.4M more, on an encoder with 100B extra tokens of pretraining (figures from the paper, which describes the smaller GLiFormer). Yes/no questions get their own pass | Broader public data, fewer puzzles |
| system-one-open, Gemma 4 E2B | 0.732 | 0.671 | 69 public datasets against our 8; rank 64 LoRA on attention only | Broader public data, fewer puzzles |

Jev is left out on purpose. Its recipe and size are not public. Oumi's tests suggest it is built on Qwen3.5-35B-A3B, which has 35B
parameters and uses about 3B of them per token.

## Run it

Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[serve,dev]'
pytest -q                      # tiny random models, no GPU; can take 10 to 20 minutes
gemma-decide data              # downloads the public datasets and builds data/*.jsonl
```

### Train on a cloud GPU

The scripts use [Modal](https://modal.com) with an L4 GPU, or an A10 if no L4 is free.

```bash
pip install modal && modal setup
# In the Modal dashboard, add a secret named "huggingface" holding HF_TOKEN (a token with write access)

# Builds the dataset on a Modal volume. The other jobs read it from there, so this has to run once first
modal run --detach modal_train.py --repo-id gemma-decide-v2 --run-name v2 --steps 8000

modal run --detach modal_aligned.py --kind embedding    # about 100 minutes of training
modal run --detach modal_aligned.py --kind encoder      # about 90
modal run --detach modal_aligned.py --kind decoder      # about 140
modal run --detach modal_aligned.py --kind oumi         # optional: Gemma 4 E2B with Oumi's recipe
```

Each `modal_aligned.py` job scores the stock model, trains for a fixed time, scores the best checkpoint and pushes it to a Hugging Face
repo under the token's own user. The repo is private unless you pass `--no-private`. If the machine is interrupted, the job carries on
from its last save. A finished job is not trained again: pass a new `--run-name` for a fresh one.

### Train on your own GPU

The defaults are meant for a 24 GB GPU.

```bash
gemma-decide aligned --kind embedding --out runs/embedding --minutes 100
gemma-decide aligned --kind encoder   --out runs/encoder   --minutes 90
gemma-decide aligned --kind decoder   --out runs/decoder   --minutes 140 --lr 1e-4
```

The model ends up in `runs/<name>/final`, with its before and after tables in `report.md`.

## Data

| Used for | Datasets |
|---|---|
| Training, and testing on unseen rows | BANKING77, CLINC150, AG News, GoEmotions, SST-5, Davidson et al. hate speech, SMS Spam, HWU64, and 14 kinds of generated puzzle |
| Choosing the checkpoint, never trained on | TweetEval irony, emotion and sentiment, Medical Abstracts, PIQA |
| Testing only, never trained on | SNIPS, TREC, and 2 kinds of generated puzzle |
| Scoring only | [JevBench](https://github.com/fstandhartinger/jevbench) public items |

The checkpoint is the one with the lowest average loss on held-out rows and on the five datasets in the second line. Choosing it on the
training tasks alone rewards a model for specializing.

JevBench items are never used for training, tuning or choosing a checkpoint. The code refuses to score if one of them turns up in the
training data. Our number is plain accuracy on the public items, not the leaderboard's JevBench Score.

Two datasets contain slurs and offensive posts. Check each dataset's own license before using a trained model commercially.

To add your own task, append rows to `data/train.jsonl`, `calib.jsonl` and `test.jsonl`:

```json
{"task": "routing", "state": "...", "questions": [{"type": "choice", "instructions": "Which team?", "options": [["billing", "payments"], ["legal", ""]], "target": [1.0, 0.0]}]}
```

## What was tried first

**EmbeddingGemma 2 with new tokens only** (`gemma_decide/model.py`, `modal_train.py`). It read every answer from new option tokens and
stopped using the similarity score.

| Accuracy | Stock | First try |
|---|---|---|
| Trained datasets, unseen rows | 0.451 | 0.759 |
| Datasets never trained on | 0.489 | 0.520 |
| BANKING77, all 3,080 test rows | 0.921 | 0.899 |
| SNIPS intents, never trained on | 0.903 | 0.794 |
| JevBench (margin about 0.06) | 0.584 | 0.541 |

It became a good classifier for the tasks it practiced and lost some of what the stock model did well. That is why the current version
keeps the similarity score. [`docs/decision-model-explained.md`](docs/decision-model-explained.md) works through this first version by hand.

**Averaging its weights with the stock model's** (`gemma_decide/average.py`) did not bring the loss back: JevBench fell to 0.506.

**EmbeddingGemma 2 with a second score that is free to learn** (`--kind embedding --run-name question`). This score reads the state, the
question and the options together. Its influence next to the similarity score fell from 0.11 at step 50 to 0.01 at step 1,250 of 1,366, so
the model learned to ignore it. Our best guess is the data: most of the public datasets ask the same question in every row, so reading it
rarely helps. The run was interrupted before the end and never scored on the test sets or JevBench. The published model is the earlier one.

**ModernBERT-large, one option at a time** (`--kind cloze`). It asked "Is the proposed answer correct?" once per option. It worked: 0.413 to
0.862 on trained datasets, 0.424 to 0.574 on new ones and 0.485 to 0.584 on JevBench (71 items fixed, 48 broken, p = 0.04). But a question
with 77 options needs 77 passes, which is not how a decision model should work.

**Letters without protection** (`gemma_decide/words.py`) trains Gemma 4 E2B to pick a letter with no penalty for losing right answers. It
scored the same on JevBench (0.671) and 0.827 on new datasets, but fell from 0.813 to 0.673 on TREC. With the penalty, TREC stayed at 0.817.

This first version also has a server that answers many questions about one state in a single pass:

```bash
gemma-decide train --steps 4000 --out runs/v1
gemma-decide calibrate runs/v1/best
gemma-decide serve runs/v1/best      # POST http://127.0.0.1:8000/decide
```

## Files

| File | What it does |
|---|---|
| `aligned.py`, `modal_aligned.py` | The three current models: training, scoring, loading |
| `data.py`, `synth.py`, `devsets.py` | Public datasets, generated puzzles, and the checkpoint-choosing sets |
| `jevbench.py` | Loads the pinned JevBench items and checks that none were trained on |
| `stock.py`, `decoder.py`, `modal_stock.py`, `modal_decoder.py` | Scores for untrained models |
| `model.py`, `train.py`, `infer.py`, `server.py`, `modal_train.py` | The first version of EmbeddingGemma 2 |
| `words.py`, `average.py`, `modal_words.py`, `modal_average.py` | The letter and averaging experiments |

## Reading the reports

`acc` is the target probability of the option picked, so where the label is a spread of probabilities it cannot reach 1. `ece` is the
calibration error: the average gap between confidence and accuracy. In the tables above, every dataset and question type counts once.

## License

The code is under the [Apache License 2.0](LICENSE). Datasets and base models keep their own licenses.
