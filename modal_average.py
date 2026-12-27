"""Average the trained EmbeddingGemma 2 with the stock model and score all three.

    modal run --detach modal_average.py

No training. The result goes to a private Hugging Face repo, gemma-decide-v3.
"""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("gemma-decide-average")
volume = modal.Volume.from_name("gemma-decide")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(Path(__file__).parent / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)


@app.function(image=image, gpu=["L4", "A10"], cpu=2, memory=16384, timeout=2 * 3600, volumes={"/vol": volume},
              secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])])
def average(run: str = "v2", private: bool = True):
    from huggingface_hub import HfApi

    api = HfApi()
    repo = api.create_repo("gemma-decide-v3", private=private, exist_ok=True).repo_id
    out = Path("/vol/words/average")
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", "average", f"/vol/runs/{run}/best", "--data", "/vol/data-v2", "--out", str(out)], check=True)
    final = out / "final"
    (final / "README.md").write_text(
        f"---\nbase_model: google/embeddinggemma-2\ntags: [decision-model]\n---\n# {repo.split('/')[-1]}\n\n"
        "A decision model: the average of stock EmbeddingGemma 2 and the same model after training.\n\n"
        f'```python\nfrom gemma_decide import Decider\ndecide = Decider("{repo}")\n```\n\n' + (final / "report.md").read_text())
    api.upload_folder(repo_id=repo, folder_path=str(final), commit_message="stock and trained weights, averaged")
    print(f"pushed: https://huggingface.co/{repo}")
