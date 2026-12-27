"""A tiny random EmbeddingGemma 2 (same classes, same layer pattern) saved like the real repo."""
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import EmbeddingGemma2Config, EmbeddingGemma2Model, PreTrainedTokenizerFast

from gemma_decide import synth


def corpus(n=300):
    import random

    from gemma_decide.prompt import state_text

    r = random.Random(0)
    for fn in {**synth.TRAIN, **synth.HELD_OUT}.values():
        for _ in range(n):
            s, qs = fn(r)
            yield state_text(s)
            for q in qs:
                yield q.instructions
                yield from (o[0] for o in q.options)


def make_tiny(path, layers=6, hidden=64, window=16, towers=False, seed=0):
    path = Path(path)
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Metaspace()
    t.decoder = decoders.Metaspace()
    extra = [chr(c) for c in range(32, 127)]
    t.train_from_iterator(corpus(), trainers.BpeTrainer(vocab_size=1200, special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"], initial_alphabet=extra))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", unk_token="<unk>")
    torch.manual_seed(seed)
    text = dict(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=4 * hidden, num_hidden_layers=layers, num_attention_heads=4,
        num_key_value_heads=2, head_dim=hidden // 4, global_head_dim=hidden // 2, hidden_size_per_layer_input=hidden,
        embedding_dim=96, sliding_window=window,
    )
    small = dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    cfg = EmbeddingGemma2Config(
        text_config=text, vision_config={"model_type": "gemma4_vision", **small} if towers else None, audio_config=None
    )
    EmbeddingGemma2Model(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path
