# gemma-decide

A Jev-style decision model on [EmbeddingGemma 2](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2), following Oumi's
[How to Build a Decision Model Like Jev](https://oumi.ai/blog/how-to-build-a-decision-model-like-jev).
A state and typed questions go in. One forward pass returns a probability for every option. No text is generated.

**Status:** two versions are trained. Accuracy, with the untrained base model scored by comparing the state's embedding with each option's:

| | untrained | v1 | v2 |
|---|---|---|---|
| Trained tasks, unseen rows (mean of 27) | 0.467 | 0.730 | 0.735 |
| New tasks (mean of 6) | 0.491 | 0.521 | 0.521 |
| JevBench public items (margin about 0.06) | 0.584 | 0.524 | 0.541 |

Training made the model much better at the tasks it practised, but not at new ones. Use it as a base for your own fixed tasks, not as
a general decision model.

## Training that starts from how the stock model answers

`gemma_decide/aligned.py` trains three models. Each starts from its stock version's own way of answering and adds to it:

| Model | How stock answers | What training adds |
|---|---|---|
| EmbeddingGemma 2 (270M) | Compares the meaning of the state with each option | A score at new option tokens, behind a gate that starts at 0, plus a penalty for drifting |
| ModernBERT-large (395M) | Fills in a blank: is this option correct, yes or no? | Nothing new; it trains the same blank and the same words |
| Gemma 4 E2B (about 2B) | Picks a labelled option as its next word | [Oumi's recipe](https://oumi.ai/blog/how-to-build-a-decision-model-like-jev), not ours: a token after each option, started from a letter, and LoRA in every layer |

The checkpoint is picked on held-out rows and on five public datasets that are never trained on. JevBench is only used for scoring.

```bash
modal run --detach modal_aligned.py --kind embedding    # about 100 minutes of training
modal run --detach modal_aligned.py --kind encoder      # about 90
modal run --detach modal_aligned.py --kind decoder      # about 140
```

## Before and after: an encoder and a decoder that already predict words

`gemma_decide/words.py` runs one experiment on two networks: ModernBERT-large (395M, fills in a blank) and Gemma 4 E2B (predicts the
next word, trained through a LoRA adapter). Options are listed as A, B, C and the answer is read from the network's own scores for those
labels. Nothing is added to the network, so the untrained and trained scores use the same prompt, readout and questions.

```bash
modal run --detach modal_words.py --kind encoder    # 75 minutes of training
modal run --detach modal_words.py --kind decoder    # 150 minutes of training
modal run --detach modal_average.py                  # EmbeddingGemma 2: average the trained and stock weights, no training
```

## Run it

Python 3.10 or newer. The weights are Apache 2.0 and download without a login.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[serve,dev]'
pytest -q                                         # about a minute
gemma-decide data                                 # downloads the public sets, builds data/*.jsonl
gemma-decide eval baseline --limit 1000           # the bar: untrained EmbeddingGemma 2, cosine similarity

# Short comparison of the two readouts before the long run
gemma-decide train --steps 400 --out runs/try-tag  --readout tag
gemma-decide train --steps 400 --out runs/try-slot --readout slot

gemma-decide train --steps 4000 --out runs/v1     # prints steps/s and time left; --resume continues
gemma-decide calibrate runs/v1/best               # one temperature per question type
gemma-decide eval runs/v1/best --json runs/v1/report.json
gemma-decide jevbench runs/v1/best                # JevBench public items, next to published models
gemma-decide bench runs/v1/best                   # tree against separate sequences
gemma-decide serve runs/v1/best                   # POST http://127.0.0.1:8000/decide
```

### On a cloud GPU, unattended

`modal_train.py` builds the data, trains, calibrates, evaluates and pushes to the Hugging Face Hub, using a Modal L4, or an A10 if no L4 is free.
It resumes by itself if the machine is interrupted, and stops after 6 hours per attempt (up to 3 attempts).

```bash
pip install modal && modal setup
# In the Modal dashboard, add a secret named "huggingface" holding HF_TOKEN (a token with write access)
modal run --detach modal_train.py --repo-id gemma-decide-smoke --run-name smoke --steps 100
modal run --detach modal_train.py --repo-id gemma-decide-v2 --run-name v2 --steps 8000
```

Use a new `--run-name` for every new run: a finished one is not trained again. The repo is created under the token's own user. It is private unless you pass `--no-private`. Load it with `Decider("YOUR_NAME/gemma-decide")`.

### Memory

If memory is tight, add `--checkpointing`, or lower `--batch-tokens` and raise `--accum` to match. Measured peak for one
full-size forward and backward pass on CPU, before about 1 GB of optimizer state:

| tokens per micro-batch | normal | `--checkpointing` |
|---|---|---|
| 512 | 3.8 GB | |
| 1024 | 5.0 GB | 3.0 GB |
| 2048 (default) | over 7 GB | 3.4 GB |

```python
from gemma_decide import Decider

decide = Decider("runs/v1/best")
decide("My payouts failed for three days.", {
    "team":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Payments, invoices and payouts", "legal": "Contracts and disputes"}},
    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    "mood":   {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
})
```

Score criteria run from the lowest level to the highest.

## What changed from the recipe, and why

| Recipe (Qwen) | Here (EmbeddingGemma 2) |
|---|---|
| Causal attention | Bidirectional inside the state and inside each question. A question sees the state; the state never sees a question. Training and serving use this same mask, so packed and separate questions give the same answers. |
| Read the model's own output head | An embedding model has none. `tag` (default) compares the readout token with each option's tag. `slot` is the recipe's version, with new output rows. |
| Reserved tokens from spare vocabulary | 268 virtual tokens with ids past the end of the vocabulary. The tokenizer cannot produce them, so text in a state cannot forge an option tag. |
| LoRA or full fine-tuning | Full fine-tuning of the 136M non-embedding weights. The token embedding table is frozen. |
| 32k tokens per question | 8,192 for the state plus any one question, the backbone's limit. |

Why `tag` is the default: on a toy task (match one word to four options, small random model, 1,500 steps) `tag` reached 89%
and `slot` stayed at the 25% chance level. `slot` did reach 100% on an easier three-option version, so it works but needs more training.
Pretrained weights could change that, hence the 400-step comparison above.

Kept as written: tags after options, shuffled options, score levels tied to rank, cross-entropy plus a ranked penalty for
scores, soft labels where the truth is uncertain, temperature per question type, calibration reported per task, tree packing.
Not built: caching a state across requests, and the vocabulary swap in Part 4, which only matters for imitating Jev's tokenizer.

## Data

| Split | Contents |
|---|---|
| train, calib | BANKING77, CLINC150, AG News (single and digests), GoEmotions, SST-5, moderation votes, SMS spam, HWU64, and fourteen program-generated families |
| test | the same tasks, unseen rows |
| transfer | SNIPS, TREC, date ordering and stock levels, which never appear in training |

Moderation votes, GoEmotions, dice, draws, forecasts and unanswerable questions carry soft targets. Two datasets contain slurs
and offensive posts. Check each dataset's own licence before using a trained model commercially.

To add your own task, append rows to `data/train.jsonl` (and `calib.jsonl`, `test.jsonl`):

```json
{"task": "routing", "state": "...", "questions": [{"type": "choice", "instructions": "Which team?", "options": [["billing", "payments"], ["legal", ""]], "target": [1.0, 0.0]}]}
```

## JevBench

`gemma-decide jevbench` scores a checkpoint on the 231 public items of [JevBench](https://github.com/fstandhartinger/jevbench) (MIT),
pinned to one commit, and prints it beside published models on the same items. It uses the official rule: the most likely option must
be the right one. This is not the leaderboard's JevBench Score, which adds sealed items, calibration, speed and cost.

Keep these items out of training and out of any tuning decision, or the score stops meaning anything.

## Without any training

`gemma-decide stock`, or `modal run modal_stock.py` on the cloud data, scores the untouched EmbeddingGemma 2 in three ways: state
against options, state plus question against options, and this project's setup before its first step. One temperature per question
type is fitted on held-out rows; no weight changes. Finished runs appear in the same table.

`gemma-decide decoder`, or `modal run --detach modal_decoder.py`, scores an untrained chat model (Gemma 4 E2B by default) on the same
questions by reading its next-token logits for the option letters.

## Reading the results

`acc` is the target probability of the option picked, so on soft targets its ceiling is `ceil`, not 1. `tv` is the distance to the
target distribution. Compare `eval` against `baseline` first: on plain topic labels the untrained model may already do well, and
fine-tuning has to earn its cost. The transfer table says whether you have a decision model or only a classifier for the tasks it saw.
