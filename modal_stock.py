"""Score the stock EmbeddingGemma 2, with no training, next to every finished run.

    modal run modal_stock.py

The stock scores are saved on the volume, so running this again only reprints the table, with any
run that has finished since. Nothing is trained and nothing is pushed.
"""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("gemma-decide-stock")
volume = modal.Volume.from_name("gemma-decide")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(Path(__file__).parent / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)


@app.function(image=image, gpu=["L4", "A10"], cpu=2, memory=8192, timeout=3600, volumes={"/vol": volume})
def stock(data: str = "data-v2"):
    if not Path(f"/vol/{data}/READY").exists():
        raise SystemExit(f"{data} is not on the volume yet; run modal_train.py first")
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", "stock", "--data", f"/vol/{data}", "--runs", "/vol/runs", "--skip", "smoke"], check=True)
