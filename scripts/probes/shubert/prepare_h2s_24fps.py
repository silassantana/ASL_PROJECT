"""Re-export the five H2S 5-val videos at 640x360 while KEEPING the raw 24 fps.

The SHuBERT probe used the raw 24 fps clips (not the 12 fps ``videos_360p``
copies used by MoGloss).  The five archived files were made on 2026-12-23 by
downscaling the raw 1280x720 24 fps videos to 640x360 without changing the
frame rate or the frame count; the .srt files were copied next to them.

This script reproduces that (frames/timing identical; container bytes will not
be identical).  ffmpeg is not installed on the Windows box, so this uses
OpenCV's mp4v writer.
"""
import argparse
import os
import shutil

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help=r"e.g. D:\how-to-sign\raw_videos")
    ap.add_argument("--srt-dir", required=True, help="dir holding the five H2S val .srt files (e.g. <samples>/h2s_val_5/videos_360p)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for fn in sorted(os.listdir(args.srt_dir)):
        if not fn.endswith(".srt"):
            continue
        vid = fn[:-4]
        src = os.path.join(args.raw_dir, vid + ".mp4")
        dst = os.path.join(args.out_dir, vid + ".mp4")
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise SystemExit(f"cannot open raw video: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"{vid}: raw fps={fps:.3f} frames={n} size={w}x{h} -> {args.width}x{args.height} @ {fps:.3f} fps")
        vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (args.width, args.height))
        written = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vw.write(cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_AREA))
            written += 1
        cap.release()
        vw.release()
        print(f"  wrote {written}/{n} frames -> {dst}")
        shutil.copyfile(os.path.join(args.srt_dir, fn), os.path.join(args.out_dir, fn))


if __name__ == "__main__":
    main()
