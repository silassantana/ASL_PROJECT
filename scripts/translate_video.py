#!/usr/bin/env python3
"""Translate an ASL video file (or cached RTMPose .npz) into English text.

Uses the compact 207-dim RTMPose whole-body format (``rtmpose_features.py``)
and the MoGloss-compatible ``MotionEncoder -> Linear -> T5-base`` translator
(``mogloss_translator.py``).

Examples:
  # Auto-download the research-only MoGloss all-data model (cc-by-nc-4.0)
  python scripts/translate_video.py \
    --video path/to/signing.mp4 \
    --auto-download all_data \
    --cache-dir D:/asl_checkpoints/mogloss

  # Reuse a local checkpoint and compare real vs zero/shuffle grounding
  python scripts/translate_video.py \
    --video path/to/signing.mp4 \
    --checkpoint D:/asl_checkpoints/mogloss/weights/mogloss/setting_b/translation/mmm_joint/all_data.pt \
    --ablate-visual none
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mogloss_translator import (  # noqa: E402
    DEFAULT_T5_NAME,
    RESEARCH_CHECKPOINTS,
    download_research_checkpoint,
    load_mogloss_translator,
    translate_features,
)
from rtmpose_features import (  # noqa: E402
    FRAME_DIM,
    frame_features,
    select_primary_person,
)


def extract_video_rtmpose(
    video_path: Path,
    *,
    target_fps: float = 12.0,
    device: str = "cpu",
    save_npz: Path | None = None,
) -> tuple[np.ndarray, float]:
    """Extract normalized ``(T, 207)`` RTMPose features from an MP4/video file."""
    import cv2
    from rtmlib import Wholebody

    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    rtm_device = "cuda" if device == "cuda" else "cpu"
    wholebody = Wholebody(
        to_openpose=False,
        mode="lightweight",
        backend="onnxruntime",
        device=rtm_device,
    )

    t0 = time.monotonic()
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if not np.isfinite(src_fps) or src_fps <= 0:
        src_fps = 24.0
    stride = max(1, round(src_fps / target_fps))

    kpts_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                H, W = frame.shape[:2]
                raw_kp, raw_sc = wholebody(frame)
                kp, sc = select_primary_person(raw_kp, raw_sc)
                kpts_all.append(kp / np.array([W, H], dtype=np.float32)[None])
                scores_all.append(sc)
            idx += 1
    finally:
        cap.release()

    if not kpts_all:
        raise RuntimeError(f"no frames decoded from {video_path}")
    kpts_arr = np.stack(kpts_all, axis=0)
    scores_arr = np.stack(scores_all, axis=0)
    feats = frame_features(kpts_arr, scores_arr)
    elapsed = time.monotonic() - t0
    if save_npz is not None:
        save_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_npz,
            features=feats,
            keypoints=kpts_arr,
            scores=scores_arr,
            target_fps=np.float32(target_fps),
            source_fps=np.float32(src_fps),
        )
    return feats, elapsed


def load_features_npz(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as d:
        if "features" in d.files:
            feats = np.asarray(d["features"], dtype=np.float32)
        elif {"keypoints", "scores"}.issubset(d.files):
            feats = frame_features(d["keypoints"], d["scores"])
        else:
            raise ValueError(
                f"{npz_path} must contain 'features' (T,{FRAME_DIM}) or 'keypoints'+'scores'"
            )
    if feats.ndim != 2 or feats.shape[1] != FRAME_DIM:
        raise ValueError(f"expected features (T, {FRAME_DIM}), got {feats.shape}")
    return feats


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--video", help="Input signing video (.mp4, .mov, ...)")
    src_grp.add_argument("--features", help="Pre-extracted RTMPose .npz (features or keypoints+scores)")
    ckpt_grp = parser.add_mutually_exclusive_group(required=True)
    ckpt_grp.add_argument("--checkpoint", help="Path to MoGloss-format .pt checkpoint")
    ckpt_grp.add_argument(
        "--auto-download",
        choices=sorted(RESEARCH_CHECKPOINTS),
        help="Download a research-only (cc-by-nc-4.0) MoGloss checkpoint from HF Hub",
    )
    parser.add_argument("--cache-dir", default="checkpoints/mogloss")
    parser.add_argument("--save-features", default="", help="Optional path to cache extracted .npz")
    parser.add_argument("--t5-model", default=DEFAULT_T5_NAME)
    parser.add_argument("--target-fps", type=float, default=12.0)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ablate-visual", choices=("none", "zero", "shuffle"), default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    if args.video:
        save_npz = Path(args.save_features) if args.save_features else None
        feats, pose_s = extract_video_rtmpose(
            Path(args.video), target_fps=args.target_fps, device=device.type, save_npz=save_npz,
        )
    else:
        t0 = time.monotonic()
        feats = load_features_npz(Path(args.features))
        pose_s = time.monotonic() - t0

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else download_research_checkpoint(args.auto_download, args.cache_dir)
    )
    model, tokenizer, cfg = load_mogloss_translator(ckpt_path, device, t5_name=args.t5_model)

    t1 = time.monotonic()
    prediction = translate_features(
        model,
        tokenizer,
        feats,
        device,
        max_frames=int(cfg.get("max_len", 1024)),
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens,
        ablate_visual=args.ablate_visual,
        seed=args.seed,
    )
    infer_s = time.monotonic() - t1

    print(f"translation: {prediction}", flush=True)
    print(
        f"frames={len(feats)}  pose_s={pose_s:.2f}s  infer_s={infer_s:.2f}s  "
        f"device={device}  ablate={args.ablate_visual}",
        flush=True,
    )
    print(
        "note: research prototype only — verify accuracy with Deaf signers; "
        "do not use for medical/legal interpreting.",
        flush=True,
    )
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({
                "prediction": prediction,
                "frames": int(len(feats)),
                "pose_s": pose_s,
                "infer_s": infer_s,
                "device": str(device),
                "ablate_visual": args.ablate_visual,
                "checkpoint": str(ckpt_path),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
