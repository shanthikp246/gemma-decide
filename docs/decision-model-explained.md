# How a decision model works, with a pen and paper example

This explains the recipe in Oumi's [How to Build a Decision Model Like Jev](https://oumi.ai/blog/how-to-build-a-decision-model-like-jev),
as built in this repo on EmbeddingGemma 2. The second half works one request by hand: one state, one multiple-choice question
and one yes/no ("noul") question.

## The idea

A chat model answers by writing text, one token at a time. A decision model writes nothing. You give it a **state** (a ticket, a
document, a JSON record) and some **questions** with fixed options. It runs once and returns a probability for every option.

Two things make that work:

1. **Training:** the model answers at one position in the prompt by scoring a fixed set of options.
2. **Serving:** the state is read once, and every question about it is answered in the same pass.

## The recipe

| Step | What you do | Why |
|---|---|---|
| 1. Reserve tokens | Add a tag per option (`<opt_0>`, `<opt_1>`, ...), a pair for yes and no, one per score level, and a `<readout>` token. | Letters like "A" run out at 26 and carry meaning from pre-training. |
| 2. Lay out the prompt | State, then the question, then each option **followed by** its tag, then `<readout>`. | In a left-to-right model, a tag can only see text that comes before it. |
| 3. Score the options | At `<readout>`, compute one number (a logit) per option. Ignore everything else. | This replaces text generation. |
| 4. Softmax | Turn the logits into probabilities that add up to 1. | You get a full distribution, not just a winner. |
| 5. Train | Cross-entropy against the right answer. Shuffle the options. Use probabilities as labels where the truth is uncertain. | Shuffling stops the model learning "pick the first one". Soft labels teach it to be unsure when it should be. |
| 6. Calibrate | On held-out data, fit one temperature per question type. | So that answers given at 0.9 are right about 90% of the time. |
| 7. Serve as a tree | Pack the state once, with every question as a branch. | Extra questions then cost only their own tokens. |

### What EmbeddingGemma 2 changes

- **It reads in both directions.** Left alone, the state would see the questions, and its encoding would change with every question.
  So we block that: a question sees the state, but the state never sees a question.
- **It has no output head**, the table a chat model uses to score tokens. The recipe scores options with that table. We score each
  option at its own tag instead (`--readout tag`). The recipe's version is still there as `--readout slot`; see [the end](#the-slot-readout).

---

## The example

**State:** `payouts failed`

**Q1 (choice):** `team?` with options `billing`, `legal`, `sales`. The right answer is billing.

**Q2 (noul):** `urgent?` Five people labelled this ticket and four said yes, so the target is 0.8 yes, 0.2 no.

> **What is invented here.** The real model has 512 numbers per token and 24 layers. We use 3 numbers and one attention step. The
> embeddings and attention scores are made up to keep the sums small. All the arithmetic after that is exact, and the packing,
> mask, softmax, loss and temperature work the way the code does. Results are rounded only for display.

### Step 1. Pack everything into one sequence

| Index | Token | Branch | Position |
|---:|---|---|---:|
| 0 | `payouts` | state | 0 |
| 1 | `failed` | state | 1 |
| 2 | `team?` | Q1 | 2 |
| 3 | `billing` | Q1 | 3 |
| 4 | `<opt_0>` | Q1 | 4 |
| 5 | `legal` | Q1 | 5 |
| 6 | `<opt_1>` | Q1 | 6 |
| 7 | `sales` | Q1 | 7 |
| 8 | `<opt_2>` | Q1 | 8 |
| 9 | `<readout>` | Q1 | 9 |
| 10 | `urgent?` | Q2 | **2** |
| 11 | `yes` | Q2 | 3 |
| 12 | `<yes>` | Q2 | 4 |
| 13 | `no` | Q2 | 5 |
| 14 | `<no>` | Q2 | 6 |
| 15 | `<readout>` | Q2 | 7 |

Position restarts at 2 for Q2. Each question gets the positions it would have if it were alone after the state.

### Step 2. Decide who can see whom

| Token in... | sees state (2) | sees Q1 (8) | sees Q2 (6) |
|---|:---:|:---:|:---:|
| state | yes | no | no |
| Q1 | yes | yes | no |
| Q2 | yes | no | yes |

Allowed pairs: 2×2 + 8×(2+8) + 6×(2+6) = 4 + 80 + 48 = **132**, out of 16×16 = 256.

Q1 and Q2 can't see each other, so each gets the answer it would get if asked alone.

### Step 3. Look up the embeddings

Give the three numbers a meaning: **[money, contracts, trouble]**.

| Token | Vector | | Token | Vector |
|---|---|---|---|---|
| `payouts` | [2, 0, 0] | | `sales` | [1, 0, −1] |
| `failed` | [0, 0, 2] | | `yes` | [0, 0, 2] |
| `billing` | [2, 0, 1] | | `no` | [0, 0, −2] |
| `legal` | [0, 2, 0] | | questions, tags, `<readout>` | [0, 0, 0] |

The tags and readout start at zero here, so everything they hold after the next step was gathered from other tokens.

### Step 4. One attention step

Attention gives each token a weighted average of the tokens it can see. The weights are normally a softmax of learned scores. We
write them as simple ratios, and any token not listed gets 0.

**Each tag reads mostly its own option**, plus a little of the state, in the ratio option 8 : `payouts` 1 : `failed` 1, or 0.8, 0.1, 0.1.

```
<opt_0> = 0.8·[2, 0, 1]  + 0.1·[2, 0, 0] + 0.1·[0, 0, 2] = [1.8, 0,    1.0]
<opt_1> = 0.8·[0, 2, 0]  + 0.1·[2, 0, 0] + 0.1·[0, 0, 2] = [0.2, 1.6,  0.2]
<opt_2> = 0.8·[1, 0, −1] + 0.1·[2, 0, 0] + 0.1·[0, 0, 2] = [1.0, 0,   −0.6]

<yes>   = 0.8·[0, 0, 2]  + 0.1·[2, 0, 0] + 0.1·[0, 0, 2] = [0.2, 0,    1.8]
<no>    = 0.8·[0, 0, −2] + 0.1·[2, 0, 0] + 0.1·[0, 0, 2] = [0.2, 0,   −1.4]
```

**Each readout reads the state in light of its question.** For Q1 the ratio is `payouts` 3 : `failed` 3 : `team?` 2. For Q2 it
is `payouts` 1 : `failed` 2 : `urgent?` 1, because `failed` matters more for urgency.

```
readout Q1 = 3/8·[2, 0, 0] + 3/8·[0, 0, 2] + 2/8·[0, 0, 0] = [0.75, 0, 0.75]
readout Q2 = 1/4·[2, 0, 0] + 2/4·[0, 0, 2] + 1/4·[0, 0, 0] = [0.5,  0, 1.0]
```

The readout now holds what the question needs, and each tag holds what its option means.

### Step 5. Score each option

The logit is the dot product of the readout and the tag: multiply matching numbers, then add.

**Q1**
```
billing: 0.75·1.8 + 0·0   + 0.75·1.0    = 1.35 + 0.75 = 2.1
legal:   0.75·0.2 + 0·1.6 + 0.75·0.2    = 0.15 + 0.15 = 0.3
sales:   0.75·1.0 + 0·0   + 0.75·(−0.6) = 0.75 − 0.45 = 0.3
```

**Q2**
```
yes: 0.5·0.2 + 1.0·1.8    = 0.1 + 1.8 =  1.9
no:  0.5·0.2 + 1.0·(−1.4) = 0.1 − 1.4 = −1.3
```

(The code also has two small matrices and a scale per question type here. The matrices start out changing nothing, and we set the scale to 1.)

### Step 6. Softmax

Raise e to each logit, then divide by the total. Each question uses only its own options.

| Q1 | logit | e^logit | probability |
|---|---:|---:|---:|
| billing | 2.1 | 8.166 | **0.752** |
| legal | 0.3 | 1.350 | 0.124 |
| sales | 0.3 | 1.350 | 0.124 |
| total | | 10.866 | 1 |

| Q2 | logit | e^logit | probability |
|---|---:|---:|---:|
| yes | 1.9 | 6.686 | **0.961** |
| no | −1.3 | 0.273 | 0.039 |
| total | | 6.958 | 1 |

At serving time that is the whole job: one pass, two answers, nothing generated. The calibrated version of these numbers is in step 9.

### Step 7. Measure the loss (training only)

Cross-entropy is −Σ target × ln(probability).

```
Q1: −1·ln(0.752)                                          = 0.286
Q2: −0.8·ln(0.961) − 0.2·ln(0.039) = 0.032 + 0.648        = 0.680
batch loss = (0.286 + 0.680) / 2                          = 0.483
```

Q2 got the "right" answer and still has the larger loss. It said 96% when the honest answer was 80%. The best possible Q2 loss
is 0.500, reached at exactly 0.8, and not zero.

### Step 8. Learn from it

For softmax with cross-entropy, the gradient on each logit is simply **probability − target**.

| | probability | target | difference | effect |
|---|---:|---:|---:|---|
| billing | 0.752 | 1 | −0.248 | push up |
| legal | 0.124 | 0 | +0.124 | push down |
| sales | 0.124 | 0 | +0.124 | push down |
| yes | 0.961 | 0.8 | +0.161 | push **down** |
| no | 0.039 | 0.2 | −0.161 | push **up** |

This is why soft labels matter. With a hard "yes" label, training would push 0.961 even higher. With 0.8, it pulls the model back.

Real training updates the weights that produced these vectors. To see the effect by hand, move the tag vectors directly:
new tag = old tag − 0.5 × difference × readout. We treat each question's loss separately.

```
<opt_0>: [1.8, 0, 1.0] + 0.5·0.248·[0.75, 0, 0.75] = [1.893, 0, 1.093]
new billing logit = 0.75·1.893 + 0.75·1.093        = 2.240
```

Doing the same for every tag gives:

| | logits before | logits after | probability before | probability after | loss |
|---|---|---|---:|---:|---|
| Q1 billing | 2.1, 0.3, 0.3 | 2.240, 0.230, 0.230 | 0.752 | **0.789** | 0.286 → 0.237 |
| Q2 yes | 1.9, −1.3 | 1.80, −1.20 | 0.961 | **0.953** | 0.680 → 0.648 |

Q1 grew more confident and Q2 less, each moving toward its target.

### Step 9. Calibrate

After training, the weights are frozen. On held-out questions we find the temperature T, one per question type, that makes
confidence match accuracy. Every logit is divided by T before the softmax. The values below are made up; the real ones come from
`gemma-decide calibrate`. We apply them to the step 5 logits.

```
Q1, choice, T = 1.25:   2.1, 0.3, 0.3  →  1.68, 0.24, 0.24  →  0.678, 0.161, 0.161
Q2, noul,   T = 2:      1.9, −1.3      →  0.95, −0.65       →  0.832, 0.168
```

The winner never changes, only how sure the model claims to be. One temperature applies to every question of its type, so it fixes steady
overconfidence. It can't make the model sure on one question and unsure on another. Only the labels can do that.

### Step 10. What packing saved

| | Tokens processed |
|---|---:|
| Two separate sequences: (2 + 8) + (2 + 6) | 18 |
| One tree: 2 + 8 + 6 | 16 |

That is a small gain because the state is only 2 tokens. With an 8,000-token state and 32 questions of 60 tokens each, it is
32 × 8,060 = 257,920 against 8,000 + 32 × 60 = 9,920, or **26 times fewer**.

---

## The third question type: score

A score question picks a level, such as calm, annoyed or furious. It works like Q1 with two differences: each level always keeps
the same tag, and the loss adds a penalty for how far off the answer is.

Say the truth is level 3. Both models below give it 0.3, so cross-entropy is the same (1.204). The penalty compares running totals:

| Model says | Running totals | Truth | Squared gaps, summed and divided by 2 |
|---|---|---|---|
| 0.1, 0.6, 0.3 (near miss) | 0.1, 0.7, 1 | 0, 0, 1 | (0.01 + 0.49) / 2 = **0.25** |
| 0.6, 0.1, 0.3 (far miss) | 0.6, 0.7, 1 | 0, 0, 1 | (0.36 + 0.49) / 2 = **0.425** |

## The slot readout

The recipe scores options in a slightly different way. Each tag has a fixed row in an output table, and the logit is
`readout · row`. Steps 6 to 10 stay the same.

The difference is what the readout has to know. With `tag`, it only needs to resemble the right option, because the tag already
holds that option's meaning. With `slot`, the row for `<opt_0>` is the same whether option 0 is billing or legal. The readout has to
find the matching option **and** carry over its slot number. A chat model has practice at this from multiple-choice text and brings a
trained output table. EmbeddingGemma 2 has no such table, so it has more to learn.

## Where this lives in the code

| Steps | File | Function |
|---|---|---|
| 1 | `gemma_decide/prompt.py` | `Encoder.pack` |
| 2 | `gemma_decide/model.py` | `tree_masks` |
| 3 to 5 | `gemma_decide/model.py` | `DecisionModel.forward` |
| 6, 9 | `gemma_decide/infer.py` | `Decider.__call__` |
| 7 | `gemma_decide/model.py` | `decision_loss` |
| 8 | `gemma_decide/train.py` | `train` |
| 9 (fitting T) | `gemma_decide/evaluate.py` | `fit_temperatures` |
| 10 | `gemma_decide/bench.py` | `bench` |
