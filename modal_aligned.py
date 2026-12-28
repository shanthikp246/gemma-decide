"""Train each model starting from the way its stock version already answers.

    modal run --detach modal_aligned.py --kind embedding    # EmbeddingGemma 2: similarity plus new tokens
    modal run --detach modal_aligned.py --kind encoder      # ModernBERT-large: a blank after every option
    modal run --detach modal_aligned.py --kind decoder      # Gemma 4 E2B: picks a letter, plus LoRA

Each scores the stock model, trains for a fixed time, keeps the checkpoint that does best on held-out
rows and on five datasets never trained on, scores that, and pushes it to a private Hugging Face repo.
JevBench is used for scoring only. If the machine is taken away the job restarts and carries on.
"""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("gemma-decide-aligned")
volume = modal.Volume.from_name("gemma-decide")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "peft>=0.18", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(Path(__file__).parent / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)
SETUP = {
    "embedding": dict(minutes=100, lr=2e-5, repo="decide-embeddinggemma2-270m", base="google/embeddinggemma-2", out="embedding-2"),
    "encoder": dict(minutes=90, lr=2e-5, repo="decide-modernbert-395m-onepass", base="answerdotai/ModernBERT-large", out="encoder-onepass"),
    "decoder": dict(minutes=140, lr=1e-4, repo="decide-gemma4-e2b-letters", base="google/gemma-4-E2B-it", out="decoder-letters"),
    # Oumi's recipe, kept for comparison: it changes the prompt, and started below the stock model
    "oumi": dict(minutes=140, lr=1e-4, repo="decide-gemma4-e2b", base="google/gemma-4-E2B-it", out="decoder"),
}


@app.function(image=image, gpu=["L4", "A10"], cpu=2, memory=24576, timeout=5 * 3600, retries=1, volumes={"/vol": volume},
              secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])])
def aligned(kind: str, minutes: int = 0, run_name: str = "", private: bool = True):
    from huggingface_hub import HfApi

    s = SETUP[kind]
    api, tail = HfApi(), f"-{run_name}" if run_name else ""
    repo = api.create_repo(s["repo"] + tail, private=private, exist_ok=True).repo_id
    out = Path("/vol/aligned") / (s.get("out", kind) + tail)
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", "aligned", "--kind", kind, "--data", "/vol/data-v2", "--out", str(out),
                    "--minutes", str(minutes or s["minutes"]), "--lr", str(s["lr"])], check=True)
    final = out / "final"
    (final / "README.md").write_text(
        f"---\nbase_model: {s['base']}\ntags: [decision-model]\n---\n# {repo.split('/')[-1]}\n\n"
        f"A decision model made from `{s['base']}`. Load it with the `gemma_decide` package:\n\n"
        f'```python\nfrom gemma_decide.aligned import load_model\ndecide = load_model("{repo}")\n'
        'decide("My payouts failed for three days.", {"urgent": {"type": "noul", "instructions": "Is this urgent?"}})\n```\n\n' + (final / "report.md").read_text())
    api.upload_folder(repo_id=repo, folder_path=str(final), commit_message="Trained from the stock model's own way of answering")
    print(f"pushed: https://huggingface.co/{repo}")
