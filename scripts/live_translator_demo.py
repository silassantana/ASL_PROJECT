#!/usr/bin/env python3
"""Live webcam ASL -> English research demo (RTMPose 207-d + MoGloss/T5).

Controls:
  SPACE  Start / stop recording a signing phrase and translate it
  z      Toggle zero-visual sanity control (shows what the model outputs blind)
  r      Clear current phrase buffer
  q      Quit

Requires ``rtmlib``, ``onnxruntime``, ``opencv-python``, and ``transformers``.
This is an experimental research demo, NOT a production interpreter.
"""

from __future__ import annotations

import argparse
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
from rtmpose_features import frame_features, select_primary_person  # noqa: E402


def _wrap_text(text: str, width: int = 58) -> list[str]:
    words = text.split()
    lines, cur = [], []
    for w in words:
        if sum(len(x) + 1 for x in cur) + len(w) > width and cur:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines[:3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ckpt_grp = parser.add_mutually_exclusive_group(required=True)
    ckpt_grp.add_argument("--checkpoint", help="Path to MoGloss-format .pt checkpoint")
    ckpt_grp.add_argument("--auto-download", choices=sorted(RESEARCH_CHECKPOINTS))
    parser.add_argument("--cache-dir", default="checkpoints/mogloss")
    parser.add_argument("--t5-model", default=DEFAULT_T5_NAME)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--target-fps", type=float, default=12.0)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    import cv2
    from rtmlib import Wholebody

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")
    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else download_research_checkpoint(args.auto_download, args.cache_dir)
    )
    print(f"Loading translator on {device} ...", flush=True)
    model, tokenizer, cfg = load_mogloss_translator(ckpt_path, device, t5_name=args.t5_model)
    wholebody = Wholebody(
        to_openpose=False,
        mode="lightweight",
        backend="onnxruntime",
        device="cuda" if device.type == "cuda" else "cpu",
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera index {args.camera}")

    recording = False
    ablate_zero = False
    last_sample = 0.0
    sample_interval = 1.0 / max(args.target_fps, 1.0)
    kpts_buf: list[np.ndarray] = []
    scores_buf: list[np.ndarray] = []
    subtitle = "Press SPACE to sign a sentence, SPACE again to translate"
    meta_line = "RESEARCH DEMO — not for medical/legal use"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            if recording and (now - last_sample) >= sample_interval:
                H, W = frame.shape[:2]
                raw_kp, raw_sc = wholebody(frame)
                kp, sc = select_primary_person(raw_kp, raw_sc)
                kpts_buf.append(kp / np.array([W, H], dtype=np.float32)[None])
                scores_buf.append(sc)
                last_sample = now

            overlay = frame.copy()
            h, w = overlay.shape[:2]
            cv2.rectangle(overlay, (0, h - 125), (w, h), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

            status = f"{'REC' if recording else 'IDLE'} ({len(kpts_buf)}f)"
            if ablate_zero:
                status += " [ZERO-ABLATION]"
            cv2.putText(frame, status, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 0, 255) if recording else (80, 220, 80), 2)
            for i, line in enumerate(_wrap_text(subtitle)):
                cv2.putText(frame, line, (14, h - 88 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
            cv2.putText(frame, meta_line, (14, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
            cv2.imshow("ASL -> English (Research Demo)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("z"):
                ablate_zero = not ablate_zero
            elif key == ord("r"):
                recording = False
                kpts_buf.clear()
                scores_buf.clear()
                subtitle = "Buffer cleared. Press SPACE to sign."
            elif key == 32:  # SPACE
                if not recording:
                    recording = True
                    kpts_buf.clear()
                    scores_buf.clear()
                    last_sample = 0.0
                    subtitle = "Signing... press SPACE when done"
                else:
                    recording = False
                    if len(kpts_buf) < 4:
                        subtitle = "Too short — try signing a full phrase."
                    else:
                        t0 = time.monotonic()
                        feats = frame_features(np.stack(kpts_buf), np.stack(scores_buf))
                        pred = translate_features(
                            model, tokenizer, feats, device,
                            max_frames=int(cfg.get("max_len", 1024)),
                            num_beams=args.num_beams,
                            ablate_visual="zero" if ablate_zero else "none",
                        )
                        dt = time.monotonic() - t0
                        subtitle = pred or "(empty)"
                        meta_line = f"{len(feats)}f | {dt:.2f}s | {'ZERO' if ablate_zero else 'REAL'}"
                        print(f"[{meta_line}] {subtitle}", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
