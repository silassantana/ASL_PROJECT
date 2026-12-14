#!/usr/bin/env python3
"""Build an official-split How2Sign segment H5 from per-video landmark caches.

Unlike ``build_segment_h5.py`` (YouTube-ASL, random video-level split), this
builder preserves the official How2Sign train/val/test split and uses the
per-video caches written by ``extract_how2sign_poses.py``.

H5 layout (same clip/text schema as the other seq2seq H5 files):

    /train/clips/{i}      [T, 1629] float32, gzip
    /train/texts/{i}      scalar bytes (UTF-8 sentence)
    /train/video_names/{i} scalar bytes (source VIDEO_NAME, for analysis)
    /train/n              scalar int
    /val/..., /test/...
    /stats/mean           [1629] float32
    /stats/std            [1629] float32
    attrs: source, target_fps, splits, min_dur, max_dur

Default filters are intentionally permissive (0.25 s minimum, no maximum,
non-empty text) so the test set stays close to the official split.  Override
``--max-dur`` / ``--min-dur`` if you need a training-specific subset.

Usage:
  python build_how2sign_h5.py \
    --data-dir D:/how-to-sign \
    --cache-dir D:/how2sign_pose_cache \
    --output D:/how2sign_segments_v1.h5
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from how2sign_data import (  # noqa: E402
    POSE_DIM,
    SPLITS,
    add_motion_features,
    cache_filename,
    clean_text,
    group_by_video,
    read_realigned_csv,
    slice_clip,
)


def _add_stats(poses: np.ndarray, total_sum: np.ndarray, total_sq: np.ndarray) -> int:
    arr = np.asarray(poses, dtype=np.float64)
    total_sum += arr.sum(axis=0)
    total_sq += np.square(arr).sum(axis=0)
    return len(arr)


def build(
    data_dir: str | Path,
    cache_dir: str | Path,
    output: str | Path,
    splits: list[str] | None = None,
    min_dur: float = 0.25,
    max_dur: float = 0.0,
    min_chars: int = 1,
    compression_opts: int = 4,
) -> dict:
    """Build the H5 and return a summary dictionary."""
    data_dir = Path(data_dir).expanduser().resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    splits = list(splits or SPLITS)
    unknown = [s for s in splits if s not in SPLITS]
    if unknown:
        raise ValueError(f"unknown split(s): {unknown}")

    if not data_dir.is_dir():
        raise FileNotFoundError(f"data-dir not found: {data_dir}")
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"cache-dir not found: {cache_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output.with_name(output.name + ".tmp")

    # Check CSVs exist before doing any expensive work.
    for split in splits:
        csv_path = data_dir / f"how2sign_realigned_{split}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing official CSV for {split}: {csv_path}")

    stats_sum = np.zeros(POSE_DIM, dtype=np.float64)
    stats_sq = np.zeros(POSE_DIM, dtype=np.float64)
    stats_frames = 0
    target_fps: float | None = None
    summary: dict = {
        "output": str(output),
        "splits": {},
        "missing_cache": 0,
        "bad_cache": 0,
    }

    try:
        with h5py.File(tmp_output, "w") as f:
            for split in splits:
                rows = read_realigned_csv(
                    data_dir / f"how2sign_realigned_{split}.csv", split=split,
                )
                grouped = group_by_video(rows)
                clips_grp = f.create_group(f"{split}/clips")
                texts_grp = f.create_group(f"{split}/texts")
                names_grp = f.create_group(f"{split}/video_names")
                n_written = 0
                skipped_filter = 0
                skipped_short = 0
                split_missing = 0
                split_bad = 0

                for video_name, video_rows in tqdm(
                    grouped.items(), desc=f"{split}: videos", unit="video", leave=False,
                ):
                    cache_path = cache_dir / cache_filename(video_name)
                    if not cache_path.is_file():
                        split_missing += 1
                        continue
                    try:
                        with np.load(cache_path, allow_pickle=False) as cached:
                            landmarks = np.asarray(cached["landmarks"], dtype=np.float32)
                            video_fps = float(cached["target_fps"])
                    except Exception:
                        split_bad += 1
                        continue

                    if landmarks.ndim != 2 or landmarks.shape[1] != 543:
                        split_bad += 1
                        continue
                    if target_fps is None:
                        target_fps = video_fps
                    elif abs(video_fps - target_fps) > 1e-6:
                        raise ValueError(
                            f"mixed target_fps in cache: found {target_fps}, "
                            f"but {cache_path} has {video_fps}. Extract one dataset at a time."
                        )

                    poses = add_motion_features(landmarks)

                    for row in video_rows:
                        duration = row["end"] - row["start"]
                        text = clean_text(row["text"])
                        if duration < min_dur:
                            skipped_filter += 1
                            continue
                        if max_dur > 0 and duration > max_dur:
                            skipped_filter += 1
                            continue
                        if len(text) < min_chars:
                            skipped_filter += 1
                            continue

                        clip = slice_clip(poses, row["start"], row["end"], target_fps)
                        if len(clip) < 2:
                            skipped_short += 1
                            continue
                        clip = np.ascontiguousarray(clip, dtype=np.float32)

                        key = str(n_written)
                        clips_grp.create_dataset(
                            key,
                            data=clip,
                            dtype="float32",
                            compression="gzip",
                            compression_opts=compression_opts,
                        )
                        texts_grp.create_dataset(key, data=text.encode("utf-8"))
                        names_grp.create_dataset(key, data=video_name.encode("utf-8"))

                        if split == "train":
                            stats_frames += _add_stats(clip, stats_sum, stats_sq)
                        n_written += 1

                f[f"{split}/n"] = n_written
                summary["splits"][split] = {
                    "segments": n_written,
                    "videos": len(grouped),
                    "missing_cache_videos": split_missing,
                    "bad_cache_videos": split_bad,
                    "skipped_filter": skipped_filter,
                    "skipped_short": skipped_short,
                }
                summary["missing_cache"] += split_missing
                summary["bad_cache"] += split_bad

            if target_fps is None:
                raise RuntimeError("no usable landmark caches found; run extraction first")
            if stats_frames == 0:
                raise RuntimeError("no train frames were written; cannot compute normalisation stats")

            mean = (stats_sum / stats_frames).astype(np.float32)
            var = stats_sq / stats_frames - np.square(mean.astype(np.float64))
            std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
            f["stats/mean"] = mean
            f["stats/std"] = std
            f.attrs["source"] = "how2sign"
            f.attrs["target_fps"] = float(target_fps)
            f.attrs["splits"] = ",".join(splits)
            f.attrs["min_dur"] = float(min_dur)
            f.attrs["max_dur"] = float(max_dur)
            f.attrs["representation"] = "543 landmarks + velocity + acceleration (1629)"
    except Exception:
        if tmp_output.exists():
            tmp_output.unlink()
        raise

    os.replace(tmp_output, output)
    summary["target_fps"] = float(target_fps)
    summary["stats_frames"] = stats_frames
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", default=",".join(SPLITS))
    parser.add_argument("--min-dur", type=float, default=0.25)
    parser.add_argument("--max-dur", type=float, default=0.0,
                        help="0 means no upper limit (default: no limit)")
    parser.add_argument("--min-chars", type=int, default=1)
    parser.add_argument("--compression-opts", type=int, default=4,
                        help="gzip level (0-9; 0 uses default HDF5 compression)")
    args = parser.parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        parser.error("--splits must name at least one split")

    summary = build(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        output=args.output,
        splits=splits,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        min_chars=args.min_chars,
        compression_opts=args.compression_opts,
    )
    print(f"Wrote {summary['output']}  target_fps={summary['target_fps']:g}")
    for split, info in summary["splits"].items():
        print(
            f"  {split}: {info['segments']} clips from {info['videos']} videos "
            f"(missing={info['missing_cache_videos']}, bad={info['bad_cache_videos']}, "
            f"filtered={info['skipped_filter']})"
        )
    if summary["missing_cache"]:
        print(f"  warning: {summary['missing_cache']} video cache file(s) missing")
    if summary["bad_cache"]:
        print(f"  warning: {summary['bad_cache']} unreadable cache file(s)")
    print(f"  train normalisation frames: {summary['stats_frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
