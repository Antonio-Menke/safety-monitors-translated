"""Run reproduce/paper.ipynb top to bottom on one Modal GPU (L40S, 48 GB), from nothing: downloads the datasets and models, reads, scores, compares.
No Modal volumes: the results (JSON, logs, figures, the executed notebook) come back to reproduce/modal_out/<run>/ as small tar files, a
snapshot every 10 minutes while the notebook runs, so a crash keeps what was done. The reads (GBs) stay in the container and are dropped.

    modal run reproduce/modal_paper.py --smoke          # ~20 min, about $0.70
    modal run reproduce/modal_paper.py                  # qwen9b + gemma4_12b, all behaviours, ~2 h, about $4

Needs a Modal secret "huggingface-token" (HF_TOKEN) with access to the gated models and datasets.
"""
import io, os, subprocess, tarfile, threading, time
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
IGNORE = [".git", ".venv", "**/__pycache__", "**/.ipynb_checkpoints", "work", "logs", "data", "docs", "figures", "paper", "examples", "tests",
          "reproduce/out", "reproduce/work", "reproduce/modal_out", "reproduce/saved", "*.ipynb.bak", "Untitled*"]
image = (modal.Image.debian_slim(python_version="3.12").apt_install("p7zip-full")   # 7z unpacks the SAE-Probes concept data
         .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers==5.23.0", "accelerate", "safetensors", "huggingface_hub[hf_transfer]", "hf_xet", "scikit-learn", "pandas", "pyarrow",
                      "scipy", "bitsandbytes==0.50.2", "pyyaml", "datasets>=2.19", "sentencepiece", "protobuf", "matplotlib", "papermill", "ipykernel", "nbformat")
         .run_commands("timeout 300 pip install -q flash-linear-attention || echo 'fla not installed (slower Qwen3.5 fallback)'")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/root/hf"})
         .add_local_dir(str(ROOT), "/root/lab", copy=True, ignore=IGNORE)
         .run_commands("pip install -q -e /root/lab --no-deps"))
app = modal.App("intentlab-paper-notebook", image=image)
WORK = Path("/root/work")


def _snapshot(final: bool) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for sub in ("out", "figures"):
            if (WORK / sub).exists():
                tf.add(WORK / sub, arcname=sub)
        nb = Path("/root/lab/reproduce/paper_executed.ipynb")
        if nb.exists():
            tf.add(nb, arcname="paper_executed.ipynb")
    return buf.getvalue()


@app.function(gpu="L40S", cpu=8, memory=65536, timeout=4 * 3600, secrets=[modal.Secret.from_name("huggingface-token")])
def notebook(smoke: bool, models: str, max_min: int):
    t0 = time.time(); log = lambda s: print(f"[remote {time.time() - t0:5.0f}s] {s}", flush=True)
    log(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    cmd = ["papermill", "--log-output", "--no-progress-bar", "reproduce/paper.ipynb", "reproduce/paper_executed.ipynb",
           "-p", "SMOKE", str(smoke), "-p", "FROM_SAVED", "False", "-p", "ALL_MODELS", "False", "-p", "WORK", str(WORK), "-y", f"MODELS: [{', '.join(repr(m) for m in models.split(','))}]"]
    p = subprocess.Popen(cmd, cwd="/root/lab", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = time.time()
    def pump():
        for ln in p.stdout:
            print(ln, end="", flush=True)
    th = threading.Thread(target=pump, daemon=True); th.start()
    while p.poll() is None:
        time.sleep(15)
        if (time.time() - t0) / 60 > max_min:
            log("time cap reached, stopping the notebook"); p.kill(); break
        if time.time() - last > 600:
            last = time.time(); yield False, _snapshot(False)
    th.join(timeout=30)
    log(f"notebook ended with code {p.returncode}")
    yield True, _snapshot(True)


@app.local_entrypoint()
def main(smoke: bool = False, models: str = "qwen9b,gemma4_12b", max_min: int = 200, trip_min: int = 230):
    run = time.strftime("%Y%m%d_%H%M") + ("_smoke" if smoke else "")
    out = HERE / "modal_out" / run; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    print(f"LOCAL results -> {out}", flush=True)
    for final, b in notebook.remote_gen(smoke, models, max_min):
        with tarfile.open(fileobj=io.BytesIO(b), mode="r:gz") as tf:
            tf.extractall(out, filter="data")
        print(f"LOCAL {time.strftime('%H:%M:%S')} {'final' if final else 'snapshot'} ({len(b) / 1e3:.0f} kB) -> {out}", flush=True)
        if (time.time() - t0) / 60 > trip_min:
            print("LOCAL TRIPWIRE: stopping", flush=True); break
    print("PAPER_NOTEBOOK_DONE", out, flush=True)
