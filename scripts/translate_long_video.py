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
    should_abstain,
    translate_features_with_scores,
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


def _active_hand_mask(scores: np.ndarray, thr: float = DEFAULT_CONF_THRESHOLD) -> np.ndarray:
    return (scores[:, 91:112].mean(axis=1) > thr) | (scores[:, 112:133].mean(axis=1) > thr)


def _active_hand_fraction(scores: np.ndarray, thr: float = DEFAULT_CONF_THRESHOLD) -> float:
    if len(scores) == 0:
        return 0.0
    return float(_active_hand_mask(scores, thr).mean())


def smart_segments(
    scores: np.ndarray,
    times: np.ndarray,
    *,
    thr: float = DEFAULT_CONF_THRESHOLD,
    min_pause_s: float = 0.5,
    min_seg_s: float = 2.0,
    max_seg_s: float = 10.0,
) -> list[np.ndarray]:
    """Split timeline into signing segments on hand-absent pauses, capped at ``max_seg_s``."""
    active = _active_hand_mask(scores, thr)
    n = len(active)
    if n == 0:
        return []
    segments: list[np.ndarray] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        seg_start = i
        last_active = i
        j = i + 1
        while j < n:
            if active[j]:
                last_active = j
            pause_dur = times[j] - times[last_active]
            seg_dur = times[j] - times[seg_start]
            if pause_dur >= min_pause_s and seg_dur >= min_seg_s:
                break
            if seg_dur >= max_seg_s:
                # Prefer cutting at the most recent brief inactive gap inside [seg_start+min_seg_s, j]
                cut = j
                for k in range(j, seg_start, -1):
                    if not active[k] and (times[k] - times[seg_start]) >= min_seg_s:
                        cut = k
                        break
                last_active = cut
                j = cut + 1
                break
            j += 1
        idx = np.arange(seg_start, min(n, last_active + 1))
        if len(idx) >= 6 and (times[idx[-1]] - times[idx[0]]) >= min_seg_s * 0.6:
            segments.append(idx)
        i = max(j, last_active + 1)
    return segments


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
    parser.add_argument("--cpu-quantize", action="store_true",
                        help="Use opt-in per-channel dynamic int8 CPU inference (fp32 default)")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0,
                        help="Block repeated n-grams during decoding (e.g. 3)")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Penalize repeated tokens during decoding (e.g. 1.2)")
    parser.add_argument("--no-clean-quotes", action="store_true",
                        help="Disable cleanup of CSV-escaped double-quote artifacts")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="Abstain/flag segments with mean_token_prob below this threshold (0=off)")
    parser.add_argument("--flag-quote-leaks", action="store_true",
                        help="Abstain/flag segments containing CSV quote artifacts")
    parser.add_argument("--flag-story-leaks", action="store_true",
                        help="Abstain/flag segments containing known storybook hallucination phrases")
    parser.add_argument("--abstain-mode", choices=("prefix", "omit", "keep"), default="prefix",
                        help="How to render abstained segments in .srt/.txt")
    parser.add_argument("--smart-segment", action="store_true",
                        help="Split on hand-absent signing pauses instead of fixed windows")
    parser.add_argument("--min-pause-s", type=float, default=0.5)
    parser.add_argument("--min-seg-s", type=float, default=2.0)
    parser.add_argument("--max-seg-s", type=float, default=10.0)
    parser.add_argument("--save-features", default="",
                        help="Optional path to cache extracted RTMPose .npz")
    parser.add_argument("--features-in", default="",
                        help="Load pre-extracted RTMPose .npz instead of re-running RTMPose")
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
    model, tokenizer, cfg = load_mogloss_translator(
        args.checkpoint, device, t5_name=args.t5_model, quantize=args.cpu_quantize
    )
    # Extract or load keypoints for the requested span once
    if args.features_in:
        t_pose0 = time.monotonic()
        with np.load(args.features_in, allow_pickle=False) as d:
            kpts_arr = np.asarray(d["keypoints"], dtype=np.float32)
            scores_arr = np.asarray(d["scores"], dtype=np.float32)
            times_arr = np.asarray(d["times"], dtype=np.float64)
            feats_all = np.asarray(d["features"], dtype=np.float32) if "features" in d.files else frame_features(kpts_arr, scores_arr)
        pose_s = time.monotonic() - t_pose0
        end_s = float(times_arr[-1]) if len(times_arr) else end_s
        print(f"Loaded {len(feats_all)} cached frames from {args.features_in}", flush=True)
    else:
        wholebody = Wholebody(
            to_openpose=False,
            mode="lightweight",
            backend="onnxruntime",
            device="cuda" if device.type == "cuda" else "cpu",
        )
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
        if args.save_features:
            sf = Path(args.save_features)
            sf.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                sf, features=feats_all, keypoints=kpts_arr,
                scores=scores_arr, times=times_arr,
            )
            print(f"Cached RTMPose features to {sf}", flush=True)

    if args.smart_segment:
        window_indices = smart_segments(
            scores_arr, times_arr,
            min_pause_s=args.min_pause_s, min_seg_s=args.min_seg_s, max_seg_s=args.max_seg_s,
        )
        print(f"Smart segmentation produced {len(window_indices)} active signing segments", flush=True)
    else:
        window_indices = []
        ws = args.start_s
        while ws < end_s - 0.5:
            we = min(end_s, ws + args.window_s)
            idx = np.where((times_arr >= ws) & (times_arr < we))[0]
            if len(idx) >= 6:
                window_indices.append(idx)
            ws += stride_s

    segments: list[dict] = []
    for idx in window_indices:
        win_start = float(times_arr[idx[0]])
        win_end = float(times_arr[idx[-1]])
        hand_frac = _active_hand_fraction(scores_arr[idx])
        if (not args.smart_segment) and hand_frac < args.min_hand_frac:
            print(
                f"[{_fmt_short_time(win_start)} -> {_fmt_short_time(win_end)}] "
                f"(skipped — hands visible {hand_frac*100:.0f}%)",
                flush=True,
            )
            continue
        t0 = time.monotonic()
        res = translate_features_with_scores(
            model, tokenizer, feats_all[idx], device,
            max_frames=int(cfg.get("max_len", 1024)),
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            repetition_penalty=args.repetition_penalty,
            ablate_visual=args.ablate_visual,
            clean_quotes=(not args.no_clean_quotes),
        )
        dt = time.monotonic() - t0
        abstained, abstain_reason = should_abstain(
            res,
            min_confidence=args.min_confidence,
            flag_quote_leaks=args.flag_quote_leaks,
            flag_story_leaks=args.flag_story_leaks,
        )
        text = res["text"]
        display_text = f"[uncertain] {text}" if (abstained and args.abstain_mode == "prefix") else text
        prob_str = f"{res['mean_token_prob']:.2f}" if res["mean_token_prob"] is not None else "n/a"
        flag_str = f" [{abstain_reason}]" if abstained else ""
        print(
            f"[{_fmt_short_time(win_start)} -> {_fmt_short_time(win_end)}] "
            f"{display_text}  ({dt:.2f}s, hands={hand_frac*100:.0f}%, p={prob_str}){flag_str}",
            flush=True,
        )
        seg = {
            "start_s": round(win_start, 2),
            "end_s": round(win_end, 2),
            "text": text,
            "frames": int(len(idx)),
            "hand_frac": round(hand_frac, 3),
            "infer_s": round(dt, 3),
            "mean_token_logprob": round(res["sequence_score"], 4) if res["sequence_score"] is not None else None,
            "mean_token_prob": round(res["mean_token_prob"], 4) if res["mean_token_prob"] is not None else None,
            "quote_artifact": bool(res["quote_artifact"]),
            "story_leak": bool(res["story_leak"]),
            "abstained": abstained,
            "abstain_reason": abstain_reason,
        }
        if res["raw_text"] != text:
            seg["raw_text"] = res["raw_text"]
        segments.append(seg)

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    srt_lines = []
    txt_lines = []
    cue_idx = 1
    for seg in segments:
        if seg["abstained"] and args.abstain_mode == "omit":
            continue
        out_text = f"[uncertain] {seg['text']}" if (seg["abstained"] and args.abstain_mode == "prefix") else seg["text"]
        srt_lines.append(
            f"{cue_idx}\n{_fmt_srt_time(seg['start_s'])} --> {_fmt_srt_time(seg['end_s'])}\n{out_text}\n"
        )
        txt_lines.append(f"[{_fmt_short_time(seg['start_s'])} -> {_fmt_short_time(seg['end_s'])}] {out_text}")
        cue_idx += 1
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
