from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gemma-decide")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("data", help="download the public sets and build the mix")
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synth-per-family", type=int, default=6000)
    p.add_argument("--offline", action="store_true", help="program-generated questions only")

    p = sub.add_parser("train")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/v1")
    p.add_argument("--base", default="google/embeddinggemma-2")
    p.add_argument("--readout", choices=["tag", "slot"], default="tag", help="tag: score each option at its own tag. slot: the recipe's fixed output rows")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-tokens", type=int, default=2048, help="padded tokens per micro-batch; sets peak memory")
    p.add_argument("--accum", type=int, default=4, help="micro-batches per step")
    p.add_argument("--checkpointing", action="store_true", help="recompute activations: less memory, slower")
    p.add_argument("--max-state", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--rps", type=float, default=1.0, help="weight of the ranked penalty on score questions")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    p.add_argument("--val-rows", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device")

    p = sub.add_parser("calibrate", help="fit one temperature per question type")
    p.add_argument("checkpoint")
    p.add_argument("--data", default="data")
    p.add_argument("--objective", choices=["nll", "ece", "band"], default="nll")
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--device")

    p = sub.add_parser("eval")
    p.add_argument("checkpoint", help='a checkpoint folder, or "baseline" for untrained EmbeddingGemma 2')
    p.add_argument("--data", default="data")
    p.add_argument("--base", default="google/embeddinggemma-2")
    p.add_argument("--limit", type=int, default=0, help="rows per split")
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--json")
    p.add_argument("--device")

    p = sub.add_parser("stock", help="score the base model with no training, next to finished runs")
    p.add_argument("--data", default="data")
    p.add_argument("--runs", default="runs")
    p.add_argument("--skip", nargs="*", default=[], help="run names to leave out of the table")
    p.add_argument("--base", default="google/embeddinggemma-2")
    p.add_argument("--json", help="where to keep the stock scores (default: inside the data folder)")
    p.add_argument("--redo", action="store_true", help="measure again even if saved")
    p.add_argument("--limit", type=int, default=0, help="rows per split")
    p.add_argument("--device")

    p = sub.add_parser("decoder", help="score an untrained chat model by its letter logits")
    p.add_argument("--model", default="google/gemma-4-E2B-it")
    p.add_argument("--data", default="data")
    p.add_argument("--per-task", type=int, default=150)
    p.add_argument("--calib-per-task", type=int, default=30)
    p.add_argument("--json")
    p.add_argument("--device")

    p = sub.add_parser("words", help="score, train and score again a model that already predicts words")
    p.add_argument("--kind", choices=["encoder", "decoder"], required=True)
    p.add_argument("--base", help="default: ModernBERT-large, or Gemma 4 E2B")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/words")
    p.add_argument("--minutes", type=float, default=75, help="training time; 0 only scores the untrained model")
    p.add_argument("--steps", type=int, default=100_000, help="upper limit on steps")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank (decoder)")
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--per-task", type=int, default=300)
    p.add_argument("--calib-per-task", type=int, default=60)
    p.add_argument("--device")

    p = sub.add_parser("aligned", help="train a model starting from the way its stock version answers")
    p.add_argument("--kind", choices=["embedding", "encoder", "decoder", "oumi", "cloze"], required=True)
    p.add_argument("--base")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/aligned")
    p.add_argument("--minutes", type=float, default=90)
    p.add_argument("--steps", type=int, default=100_000, help="upper limit on steps")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank (decoder)")
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--max-state", type=int, default=768)
    p.add_argument("--checks", type=int, default=8, help="how often the checkpoint is compared with the best one")
    p.add_argument("--val-per-task", type=int, default=30)
    p.add_argument("--per-task", type=int, default=300)
    p.add_argument("--calib-per-task", type=int, default=60)
    p.add_argument("--device")

    p = sub.add_parser("average", help="average a trained checkpoint with the stock model")
    p.add_argument("checkpoint")
    p.add_argument("--base", default="google/embeddinggemma-2")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="runs/average")
    p.add_argument("--mix", type=float, default=0.5, help="share of the trained weights")
    p.add_argument("--sweep", type=float, nargs="*", default=[0.25, 0.75], help="other mixes, scored on our own tasks only")
    p.add_argument("--per-task", type=int, default=300)
    p.add_argument("--calib-per-task", type=int, default=60)
    p.add_argument("--device")

    p = sub.add_parser("jevbench", help="score on JevBench's 231 public items")
    p.add_argument("checkpoint", help="a checkpoint folder or a Hugging Face repo id")
    p.add_argument("--data", default="data")
    p.add_argument("--json")
    p.add_argument("--device")

    p = sub.add_parser("bench")
    p.add_argument("checkpoint")
    p.add_argument("--state-tokens", type=int, default=2000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--device")

    p = sub.add_parser("serve")
    p.add_argument("checkpoint")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device")

    a = ap.parse_args(argv)
    if a.cmd == "data":
        from .data import build

        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        build(out, a.seed, a.synth_per_family, offline=a.offline)
    elif a.cmd == "train":
        from .train import train

        train(a)
    elif a.cmd == "calibrate":
        from .evaluate import calibrate

        calibrate(a)
    elif a.cmd == "eval":
        from .evaluate import evaluate

        evaluate(a)
    elif a.cmd == "stock":
        from .stock import stock

        stock(a)
    elif a.cmd == "decoder":
        from .decoder import decoder

        decoder(a)
    elif a.cmd == "words":
        from .words import words

        words(a)
    elif a.cmd == "aligned":
        from .aligned import aligned

        aligned(a)
    elif a.cmd == "average":
        from .average import average

        average(a)
    elif a.cmd == "jevbench":
        from .jevbench import jevbench

        jevbench(a)
    elif a.cmd == "bench":
        from .bench import bench

        bench(a)
    else:
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(a.checkpoint, a.device), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
