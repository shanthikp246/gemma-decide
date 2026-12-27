"""Score Gemma 4 E2B (a decoder), with no training, on JevBench and our test sets.

    modal run --detach modal_decoder.py

Nothing is trained and nothing is pushed.
"""
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("gemma-decide-decoder")
volume = modal.Volume.from_name("gemma-decide")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6", "transformers>=5.27", "safetensors", "numpy", "huggingface_hub")
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(Path(__file__).parent / "gemma_decide", "/root/gemma_decide", ignore=["__pycache__"])
)


@app.function(image=image, gpu=["L4", "A10"], cpu=2, memory=24576, timeout=2 * 3600, volumes={"/vol": volume},
              secrets=[modal.Secret.from_name("huggingface")])
def decoder(model: str = "google/gemma-4-E2B-it", data: str = "data-v2"):
    subprocess.run([sys.executable, "-m", "gemma_decide.cli", "decoder", "--model", model, "--data", f"/vol/{data}"], check=True)
