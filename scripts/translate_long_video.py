#!/usr/bin/env python3
"""Translate a long signing video into timestamped English (.srt, .txt, .json).

Reads any MP4/MOV video, samples RTMPose whole-body keypoints at ``--target-fps``
(default 12 fps), splits the timeline into fixed windows (default 6 s), skips
windows where no signer/hands are detected (so title cards and B-roll do not
emit hallucinated text), and runs ``MoGlossTranslator`` on each active window.

Example (translate the first 2 minutes locally on CPU):
  python scripts/translate_long_video.py \
    --video "D:/asl_data/samples/video.mp4" \
    --checkpoint D:/asl_checkpoints/mogloss/weights/mogloss/setting_b/translation/mmm_joint/all_data.pt \
    --start-s 0 --duration-s 120 --window-s 6 --output-prefix D:/asl_data/samples/video_first2m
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
    load_mogloss_translator,
    translate_features,
)
from rtmpose_features import (  # noqa: E402
    DEFAULT_CONF_THRESHOLD,
    frame_features,
    select_primary_person,
)


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_short_time(seconds: float) -> str:
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _active_hand_fraction(scores: np.ndarray, thr: float = DEFAULT_CONF_THRESHOLD) -> float:
    if len(scores) == 0:
        return 0.0
    hand_visible = (scores[:, 91:112].mean(axis=1) > thr) | (scores[:, 112:133].mean(axis=1) > thr)
    return float(hand_visible.mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-prefix", required=True, help="Writes <prefix>.{srt,txt,json}")
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--duration-s", type=float, default=0.0, help="0 = until end of video")
    parser.add_argument("--window-s", type=float, default=6.0)
    parser.add_argument("--stride-s", type=float, default=0.0, help="0 = same as --window-s")
    parser.add_argument("--min-hand-frac", type=float, default=0.25,
                        help="Skip windows with fewer visible-hand frames than this fraction")
    parser.add_argument("--target-fps", type=float, default=12.0)
    parser.add_argument("--t5-model", default=DEFAULT_T5_NAME)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--ablate-visual", choices=("none", "zero", "shuffle"), default="none")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    import cv2
    from rtmlib import Wholebody

    video_path = Path(args.video)
    if not video_path.is_file():
        raise SystemExit(f"video not found: {video_path}")
    stride_s = args.stride_s if args.stride_s > 0 else args.window_s
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device != "auto" else "cpu"
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_s = total_frames / src_fps if src_fps > 0 else 0.0
    end_s = min(total_s, args.start_s + args.duration_s) if args.duration_s > 0 else total_s
    frame_stride = max(1, round(src_fps / args.target_fps))
    eff_fps = src_fps / frame_stride

    print(
        f"Video: {video_path.name} ({total_s:.1f}s @ {src_fps:.2f}fps) | "
        f"Translating [{_fmt_short_time(args.start_s)} -> {_fmt_short_time(end_s)}] "
        f"in {args.window_s:g}s windows on {device}",
        flush=True,
    )
    model, tokenizer, cfg = load_mogloss_translator(args.checkpoint, device, t5_name=args.t5_model)
    wholebody = Wholebody(
        to_openpose=False,
        mode="lightweight",
        backend="onnxruntime",
        device="cuda" if device.type == "cuda" else "cpu",
    )

    # Extract keypoints for the requested span once
    t_pose0 = time.monotonic()
    start_frame = max(0, int(args.start_s * src_fps))
    end_frame = min(total_frames, int(end_s * src_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    kpts_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    times_list: list[float] = []
    rel_idx = 0
    try:
        for fidx in range(start_frame, end_frame):
            ok, frame = cap.read()
            if not ok:
                break
            if rel_idx % frame_stride == 0:
                H, W = frame.shape[:2]
                raw_kp, raw_sc = wholebody(frame)
                kp, sc = select_primary_person(raw_kp, raw_sc)
                kpts_list.append(kp / np.array([W, H], dtype=np.float32)[None])
                scores_list.append(sc)
                times_list.append(fidx / src_fps)
            rel_idx += 1
    finally:
        cap.release()
    pose_s = time.monotonic() - t_pose0
    print(f"Extracted {len(kpts_list)} frames (~{eff_fps:.1f} fps) in {pose_s:.1f}s", flush=True)

    kpts_arr = np.stack(kpts_list, axis=0)
    scores_arr = np.stack(scores_list, axis=0)
    feats_all = frame_features(kpts_arr, scores_arr)
    times_arr = np.asarray(times_list, dtype=np.float64)

    segments: list[dict] = []
    win_start = args.start_s
    while win_start < end_s - 0.5:
        win_end = min(end_s, win_start + args.window_s)
        sel = (times_arr >= win_start) & (times_arr < win_end)
        idx = np.where(sel)[0]
        if len(idx) >= 6:
            hand_frac = _active_hand_fraction(scores_arr[idx])
            if hand_frac < args.min_hand_frac:
                print(
                    f"[{_fmt_short_time(win_start)} -> {_fmt_short_time(win_end)}] "
                    f"(skipped — hands visible {hand_frac*100:.0f}%)",
                    flush=True,
                )
            else:
                t0 = time.monotonic()
                text = translate_features(
                    model, tokenizer, feats_all[idx], device,
                    max_frames=int(cfg.get("max_len", 1024)),
                    num_beams=args.num_beams,
                    max_new_tokens=args.max_new_tokens,
                    ablate_visual=args.ablate_visual,
                )
                dt = time.monotonic() - t0
                print(
                    f"[{_fmt_short_time(win_start)} -> {_fmt_short_time(win_end)}] "
                    f"{text}  ({dt:.2f}s, hands={hand_frac*100:.0f}%)",
                    flush=True,
                )
                segments.append({
                    "start_s": round(win_start, 2),
                    "end_s": round(win_end, 2),
                    "text": text,
                    "frames": int(len(idx)),
                    "hand_frac": round(hand_frac, 3),
                    "infer_s": round(dt, 3),
                })
        win_start += stride_s

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    srt_lines = []
    txt_lines = []
    for i, seg in enumerate(segments, start=1):
        srt_lines.append(
            f"{i}\n{_fmt_srt_time(seg['start_s'])} --> {_fmt_srt_time(seg['end_s'])}\n{seg['text']}\n"
        )
        txt_lines.append(f"[{_fmt_short_time(seg['start_s'])} -> {_fmt_short_time(seg['end_s'])}] {seg['text']}")
    prefix.with_suffix(".srt").write_text("\n".join(srt_lines), encoding="utf-8")
    prefix.with_suffix(".txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    prefix.with_suffix(".json").write_text(
        json.dumps({
            "video": str(video_path),
            "checkpoint": str(args.checkpoint),
            "ablate_visual": args.ablate_visual,
            "start_s": args.start_s,
            "end_s": round(end_s, 2),
            "window_s": args.window_s,
            "pose_s": round(pose_s, 2),
            "segments": segments,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {prefix}.srt / .txt / .json ({len(segments)} segments)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
