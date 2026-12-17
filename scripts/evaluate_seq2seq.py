#!/usr/bin/env python3
"""Evaluate a landmark -> English seq2seq checkpoint on a held-out H5 split.

The evaluation is deterministic, greedy decoding with SacreBLEU/WER, and can
perturb the visual input to check whether the encoder is actually used:

    python scripts/evaluate_seq2seq.py \
      --data youtube_asl_segments.h5 \
      --checkpoint checkpoints_seq2seq_baseline/best_checkpoint.pt \
      --split test \
      --metrics-out runs/baseline/test_metrics.json

    # Same checkpoint, but the visual stream is zeroed:
    python scripts/evaluate_seq2seq.py ... --ablate-visual zero

``--split`` must exist in the H5 (``test`` in the final dataset; the old
YouTube-ASL H5 only has ``train`` and ``val``).

Metrics use the same lower-case/punctuation-free normalisation as the word
model; they are not directly comparable with case-sensitive SacreBLEU-13a
literature numbers.  See ``asl_metrics.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asl_metrics import compute_metrics, ensure_metrics_available  # noqa: E402
from train_seq2seq import (  # noqa: E402
    POSE_DIM,
    SegmentDataset,
    build_model_from_checkpoint,
    collate_fn,
    decode_predictions,
    load_checkpoint,
)

DEFAULT_MAX_LEN = 48
MAX_DECODE_LEN = 510


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a landmark -> English seq2seq checkpoint (greedy).",
    )
    parser.add_argument("--data", required=True, help="Segment H5 with train/val/test groups")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint from the baseline trainer")
    parser.add_argument("--split", default="test", help="H5 split to evaluate (default: test)")
    parser.add_argument("--metrics-out", default=None, help="Path for the JSON metrics artifact")
    parser.add_argument("--predictions-out", default=None,
                        help="Optional JSONL with one prediction/reference per line")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-src", type=int, default=None,
        help="Max source frames (default: checkpoint max_src, or 600 for legacy checkpoints)",
    )
    parser.add_argument("--max-len", type=int, default=None,
                        help="Max decoded tokens (default: checkpoint config max_tgt)")
    parser.add_argument("--ablate-visual", choices=("none", "zero", "shuffle"), default="none",
                        help="Perturb the visual encoder input to test grounding")
    parser.add_argument("--ablation-seed", type=int, default=42)
    parser.add_argument("--n-examples", type=int, default=5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, ... (default: auto)")
    return parser.parse_args(argv)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_metrics_available()
    device = _resolve_device(args.device)

    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    if int(config["input_features"]) != POSE_DIM:
        raise SystemExit(
            f"checkpoint expects {config['input_features']} features, evaluator supports {POSE_DIM}"
        )
    model = build_model_from_checkpoint(checkpoint, device)
    max_len = args.max_len
    if max_len is None:
        max_len = int(config.get("max_tgt", DEFAULT_MAX_LEN))
    max_len = min(int(max_len), MAX_DECODE_LEN)
    max_src = args.max_src
    if max_src is None:
        max_src = int(config.get("max_src", 600))

    with h5py.File(args.data, "r") as f:
        if args.split not in f or "n" not in f[args.split]:
            available = [k for k in ("train", "val", "test") if k in f]
            raise SystemExit(
                f"split {args.split!r} not found in {args.data}; available: {available}"
            )
        h5_mean = np.asarray(f["stats/mean"][:], dtype=np.float32)
        h5_std = np.asarray(f["stats/std"][:], dtype=np.float32)

    normalized_from_checkpoint = checkpoint.get("normalization")
    if normalized_from_checkpoint is not None:
        mean = np.asarray(normalized_from_checkpoint["mean"], dtype=np.float32)
        std = np.asarray(normalized_from_checkpoint["std"], dtype=np.float32)
        if mean.shape != h5_mean.shape or std.shape != h5_std.shape:
            raise SystemExit("checkpoint normalization shape does not match the H5 stats")
        if not (np.allclose(mean, h5_mean) and np.allclose(std, h5_std)):
            raise SystemExit(
                "checkpoint normalization differs from this H5's train stats; "
                "refusing to mix feature scalings (use the H5 that trained the checkpoint)"
            )
        normalization_source = "checkpoint"
    else:
        mean, std = h5_mean, h5_std
        normalization_source = "h5"

    dataset = SegmentDataset(
        args.data,
        args.split,
        checkpoint["vocab"],
        max_src_frames=max_src,
        max_tgt_tokens=int(config.get("max_tgt", DEFAULT_MAX_LEN)),
        mean=mean,
        std=std,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    vocab_inv = {int(idx): word for word, idx in checkpoint["vocab"].items()}

    predictions, references = decode_predictions(
        model,
        loader,
        device,
        vocab_inv,
        max_len=max_len,
        ablate_visual=args.ablate_visual,
        ablation_seed=args.ablation_seed,
        n_examples=args.n_examples,
    )
    metrics = compute_metrics(predictions, references)

    artifact = {
        "split": args.split,
        "num_examples": metrics["num_examples"],
        "metrics": metrics,
        "ablation": {"visual": args.ablate_visual, "seed": args.ablation_seed},
        "checkpoint": str(Path(args.checkpoint)),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_source": checkpoint.get("source"),
        "max_src": max_src,
        "normalization_source": normalization_source,
        "normalization_sha256": hashlib.sha256(mean.tobytes() + std.tobytes()).hexdigest(),
        "model_config": config,
        "data": str(Path(args.data)),
        "normalization": "lowercase; punctuation stripped; SacreBLEU tokenize=none",
        "target_contract": "sos_body_eos",
    }

    print(
        f"{args.split}: n={metrics['num_examples']}  BLEU-4={metrics['bleu']:.2f}  "
        f"BLEU-1={metrics['bleu_1']:.2f}  WER={metrics['wer'] * 100:.2f}%  "
        f"visual={args.ablate_visual}",
        flush=True,
    )
    if args.metrics_out:
        out_path = Path(args.metrics_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"metrics written to {out_path}", flush=True)
    if args.predictions_out:
        out_path = Path(args.predictions_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for pred, ref in zip(predictions, references):
                f.write(json.dumps({"prediction": pred, "reference": ref}, ensure_ascii=False) + "\n")
        print(f"predictions written to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
