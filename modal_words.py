"""Before and after training, for a word-predicting encoder and for a decoder.

    modal run --detach modal_words.py --kind encoder     # ModernBERT-large, 395M
    modal run --detach modal_words.py --kind decoder     # Gemma 4 E2B, through a LoRA adapter

Each one scores the untrained model, trains it for a fixed time on the same questions, scores it
again and pushes the result to a private Hugging Face repo. JevBench is used for scoring only.
If the machine is taken away, Modal restarts the job and it carries on.
"""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("gemma-decide-words")
volume = modal.Volume.from_name("gemma-decide")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "peft>=0.18", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(Path(__file__).parent / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)
SETUP = {  # both see 8,192 padded tokens per step
    "encoder": dict(minutes=75, lr=3e-5, batch_tokens=4096, accum=2, repo="decide-modernbert-large"),
    "decoder": dict(minutes=150, lr=1e-4, batch_tokens=2048, accum=4, repo="decide-gemma4-e2b-lora"),
}


def card(repo, kind, base, report):
    lib = "" if kind == "encoder" else "library_name: peft\n"
    return (f"---\nbase_model: {base}\n{lib}tags: [decision-model]\n---\n# {repo.split('/')[-1]}\n\n"
            f"A decision model made from `{base}`. Load it with the `gemma_decide` package:\n\n"
            "```python\nfrom gemma_decide.words import WordModel\n"
            f'decide = WordModel.load("{repo}")\n'
            'decide("My payouts failed for three days.", {"urgent": {"type": "noul", "instructions": "Is this urgent?"}})\n```\n\n' + report)


@app.function(image=image, gpu=["L4", "A10"], cpu=2, memory=24576, timeout=5 * 3600, retries=1, volumes={"/vol": volume},
              secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])])
def words(kind: str, minutes: int = 0, run_name: str = "", private: bool = True):
    from huggingface_hub import HfApi

    s = SETUP[kind]
    minutes = minutes or s["minutes"]
    api = HfApi()
    # A test run gets its own folder and repo. Permission problems show up here, before any training
    repo = api.create_repo(s["repo"] + (f"-{run_name}" if run_name else ""), private=private, exist_ok=True).repo_id
    out = Path("/vol/words") / (kind + (f"-{run_name}" if run_name else ""))
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", "words", "--kind", kind, "--data", "/vol/data-v2", "--out", str(out),
                    "--minutes", str(minutes), "--lr", str(s["lr"]), "--batch-tokens", str(s["batch_tokens"]), "--accum", str(s["accum"])], check=True)
    from gemma_decide.words import BASES

    final = out / "final"
    (final / "README.md").write_text(card(repo, kind, BASES[kind], (final / "report.md").read_text()))
    api.upload_folder(repo_id=repo, folder_path=str(final), commit_message=f"{minutes} minutes of training")
    print(f"pushed: https://huggingface.co/{repo}")
