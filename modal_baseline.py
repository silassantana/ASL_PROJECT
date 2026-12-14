#!/usr/bin/env python3
"""Run the landmark -> English baseline trainer / evaluator on Modal.

Examples (run from the repo root):

    modal run modal_baseline.py::train_entry --epochs 3
    modal run modal_baseline.py::eval_entry --run-name baseline_v1 --split val
    modal run modal_baseline.py::eval_entry --run-name baseline_v1 --split val \
        --ablate-visual zero --eval-name val_zero

The existing H5 ``youtube_asl_segments.h5`` lives on the ``asl-training-data``
volume (train/val only).  Training writes checkpoint + metrics artifacts into
``/data/<run-name>/`` and commits the volume when the subprocess finishes.
"""

from __future__ import annotations

import subprocess
import sys

import modal

app = modal.App("asl-seq2seq-baseline")
volume = modal.Volume.from_name("asl-training-data", create_if_missing=False)
VOLUME_PATH = "/data"
H5_PATH = f"{VOLUME_PATH}/youtube_asl_segments.h5"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.3.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "h5py==3.11.0",
        "numpy==1.26.4",
        "tqdm==4.66.4",
        "sacrebleu==2.4.3",
        "jiwer==3.0.4",
    )
    .add_local_file("train_temporal_encoder.py", remote_path="/root/train_temporal_encoder.py")
    .add_local_file(
        "train_seq2seq_diagnostic.py", remote_path="/root/train_seq2seq_diagnostic.py"
    )
    .add_local_file("asl_metrics.py", remote_path="/root/asl_metrics.py")
    .add_local_file(
        "scripts/evaluate_seq2seq.py", remote_path="/root/scripts/evaluate_seq2seq.py"
    )
)


def _run(cmd: list[str]) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd="/root", check=True)
    volume.commit()


@app.function(image=image, gpu="A10G", volumes={VOLUME_PATH: volume}, timeout=7200)
def run_training(
    epochs: int = 3,
    run_name: str = "baseline_v1",
    resume: bool = False,
    batch_size: int = 32,
    grad_accum: int = 2,
    max_src: int = 600,
    max_tgt: int = 48,
    seed: int = 42,
    lr: float = 1e-4,
) -> None:
    cmd = [
        sys.executable,
        "/root/train_seq2seq_diagnostic.py",
        "--data", H5_PATH,
        "--save-dir", f"{VOLUME_PATH}/{run_name}",
        "--hidden-dim", "256",
        "--enc-layers", "4",
        "--dec-layers", "3",
        "--num-heads", "8",
        "--max-vocab", "4000",
        "--max-src", str(max_src),
        "--max-tgt", str(max_tgt),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--lr", str(lr),
        "--warmup-epochs", "1",
        "--num-workers", "4",
        "--amp",
        "--seed", str(seed),
    ]
    if resume:
        cmd.append("--resume")
    _run(cmd)


@app.function(image=image, gpu="A10G", volumes={VOLUME_PATH: volume}, timeout=3600)
def run_evaluation(
    run_name: str = "baseline_v1",
    split: str = "val",
    ablate_visual: str = "none",
    eval_name: str = "val_none",
    checkpoint: str = "best_checkpoint.pt",
    batch_size: int = 16,
) -> None:
    cmd = [
        sys.executable,
        "/root/scripts/evaluate_seq2seq.py",
        "--data", H5_PATH,
        "--checkpoint", f"{VOLUME_PATH}/{run_name}/{checkpoint}",
        "--split", split,
        "--batch-size", str(batch_size),
        "--ablate-visual", ablate_visual,
        "--metrics-out", f"{VOLUME_PATH}/{run_name}/eval_{eval_name}.json",
        "--predictions-out", f"{VOLUME_PATH}/{run_name}/eval_{eval_name}.jsonl",
        "--n-examples", "10",
    ]
    _run(cmd)


@app.local_entrypoint()
def train_entry(
    epochs: int = 3,
    run_name: str = "baseline_v1",
    resume: bool = False,
    batch_size: int = 32,
) -> None:
    run_training.remote(
        epochs=epochs,
        run_name=run_name,
        resume=resume,
        batch_size=batch_size,
    )


@app.local_entrypoint()
def eval_entry(
    run_name: str = "baseline_v1",
    split: str = "val",
    ablate_visual: str = "none",
    eval_name: str = "val_none",
) -> None:
    run_evaluation.remote(
        run_name=run_name,
        split=split,
        ablate_visual=ablate_visual,
        eval_name=eval_name,
    )
