"""Train on a Modal GPU, unattended, and push the result to the Hugging Face Hub.

    modal run --detach modal_train.py --repo-id gemma-decide

Everything is kept on a Modal volume. If the machine is taken away, Modal restarts the function
and it carries on from the last saved step. Finished stages are not repeated.
"""
import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("gemma-decide")
DATA = "data-v2"  # change this whenever the data code changes, so the volume rebuilds it
volume = modal.Volume.from_name("gemma-decide", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)


def cli(*args):
    print("$ gemma-decide", *args, flush=True)
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", *map(str, args)], check=True)


def card(repo_id, base, report, jb=None):
    lines = ["---", f"base_model: {base}", "tags: [decision-model]", "---", f"# {repo_id.split('/')[-1]}", "",
             "Decision model trained with the `gemma_decide` package. Load it with that package, not with `AutoModel`:", "",
             "```python", "from gemma_decide import Decider", f'decide = Decider("{repo_id}")', "```", ""]
    for split, title in (("test", "Seen tasks, unseen rows"), ("transfer", "Tasks never trained on")):
        lines += [f"## {title}", "", "| task / type | n | acc | ceiling | nll | ece |", "|---|---|---|---|---|---|"]
        lines += [f"| {k} | {m['n']} | {m['acc']:.3f} | {m['ceil']:.3f} | {m['nll']:.3f} | {m['ece']:.3f} |" for k, m in report[split].items()]
        lines.append("")
    if jb:
        lines += ["## JevBench public items", "", f"Accuracy {jb['all']['acc']:.3f} on 231 items, none used in training. By tier: "
                  + ", ".join(f"{k} {m['acc']:.3f}" for k, m in jb["tier"].items()) + ". This is not the leaderboard's JevBench Score.", ""]
    return "\n".join(lines)


def compare(ours, base):
    """Choice questions only: cosine similarity has no real way to answer yes/no or score questions."""
    print(f"\n{'choice accuracy':34s} {'untrained':>10} {'trained':>8}")
    for split in ("test", "transfer"):
        for k, m in ours[split].items():
            if k.endswith("/ choice"):
                print(f"{split + ': ' + k.split(' / ')[0]:34s} {base[split][k]['acc']:10.3f} {m['acc']:8.3f}")


def pipeline(root: Path, repo_id, run_name, steps, readout, private, base, extra=(), data_args=()):
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()
    print(f"Hugging Face user: {me['name']} | token role: {me.get('auth', {}).get('accessToken', {}).get('role')}", flush=True)
    # A bare name goes under the token's own user. Permission problems fail here, before any training
    repo_id = api.create_repo(repo_id, private=private, exist_ok=True).repo_id
    print(f"will push to {repo_id}", flush=True)
    data, run = root / DATA, root / "runs" / run_name
    if not (data / "READY").exists():
        cli("data", "--out", data, *data_args)
        (data / "READY").touch()
    if not (run / "TRAINED").exists():
        cli("train", "--data", data, "--out", run, "--base", base, "--steps", steps, "--readout", readout, "--resume", *extra)
        (run / "TRAINED").touch()
    best = run / "best"
    cli("calibrate", best, "--data", data)
    cli("eval", best, "--data", data, "--json", best / "report.json")
    (best / "README.md").write_text(card(repo_id, base, json.loads((best / "report.json").read_text())))
    api.upload_folder(repo_id=repo_id, folder_path=str(best), commit_message=f"{run_name}: {steps} steps")
    print(f"checkpoint pushed: https://huggingface.co/{repo_id}", flush=True)
    # From here on nothing can hold up the checkpoint
    cli("jevbench", best, "--data", data, "--json", best / "jevbench.json")
    report, jb = (json.loads((best / f).read_text()) for f in ("report.json", "jevbench.json"))
    (best / "README.md").write_text(card(repo_id, base, report, jb))
    api.upload_folder(repo_id=repo_id, folder_path=str(best), commit_message="JevBench public items")
    # The untrained model's result is kept for later runs
    baseline = data / "baseline.json"
    if not baseline.exists():
        cli("eval", "baseline", "--base", base, "--data", data, "--json", baseline)
    compare(report, json.loads(baseline.read_text()))
    print("done")


@app.function(
    image=image,
    gpu=["L4", "A10"],  # first one free. Both have 24 GB and native bfloat16; a T4 has neither
    cpu=2,
    memory=8192,
    timeout=6 * 3600,
    retries=2,
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def train(repo_id: str, run_name: str = "v1", steps: int = 4000, readout: str = "tag", private: bool = True, lr: float = 5e-5):
    # Same 8,192 tokens per step as the CLI default, in fewer and larger pieces
    pipeline(Path("/vol"), repo_id, run_name, steps, readout, private, "google/embeddinggemma-2",
             ["--batch-tokens", 4096, "--accum", 2, "--eval-every", 500, "--lr", lr])
