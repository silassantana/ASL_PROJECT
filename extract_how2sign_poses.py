#!/usr/bin/env python3
"""Extract MediaPipe Holistic landmarks for How2Sign videos.

This is the How2Sign counterpart to ``scrape_youtube_asl.py``.  It samples frames
on an exact time grid (target frame ``k`` at ``k / target_fps`` seconds), which
fixes the integer-stride/time-base mismatch in the older extractor.

Output is one compressed ``.npz`` per video under ``--cache-dir``:

    landmarks    [T, 543] float32   (426 real coordinates + 117 zero pad)
    source_fps   scalar float32
    target_fps   scalar float32
    source_frames scalar int64

The H5 builder (``build_how2sign_h5.py``) adds velocity/acceleration and slices
the official realigned CSVs.  Existing caches with the same target_fps are
skipped, so the extraction is resumable.

Power-loss safety: each cache is written to a temporary file, synced, and then
atomically renamed into place.  On restart, only caches that load, match the
time grid and expected frame count, and contain finite values are skipped;
anything else is re-extracted.  Stale ``*.tmp.npz`` files are ignored and can
be deleted after confirming no extraction process is running.

Usage:
  python extract_how2sign_poses.py \
    --data-dir D:/how-to-sign \
    --cache-dir D:/how2sign_pose_cache

The script needs the optional ``mediapipe`` extra and OpenCV.  It is CPU-bound;
MediaPipe already uses multiple threads, so ``--workers 1`` is the safe default.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from how2sign_data import (  # noqa: E402
    DEFAULT_TARGET_FPS,
    SPLITS,
    cache_filename,
    expected_target_frames,
    read_realigned_csv,
    source_frame_for_target,
)


def _cache_ok(path: Path, target_fps: float, model_complexity: int = 1) -> bool:
    """Return True only for a complete, shape-consistent per-video cache.

    Caches are written to a temporary file and then atomically moved into
    place, so a power loss can at worst leave a ``*.tmp.npz`` file behind; that
    file is ignored.  This check additionally rejects a damaged/partial cache
    (wrong shape, non-finite values, wrong sampling grid, or wrong frame count)
    so a restarted run re-extracts that video instead of trusting it.
    """
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as cached:
            if not {"landmarks", "target_fps", "model_complexity"}.issubset(cached.files):
                return False
            if abs(float(cached["target_fps"]) - float(target_fps)) > 1e-6:
                return False
            if int(cached["model_complexity"]) != int(model_complexity):
                return False
            landmarks = cached["landmarks"]
            if landmarks.ndim != 2 or landmarks.shape[1] != 543 or landmarks.shape[0] < 2:
                return False
            if not np.isfinite(landmarks).all():
                return False
            if "source_fps" in cached and "source_frames" in cached:
                expected = expected_target_frames(
                    int(cached["source_frames"]),
                    float(cached["source_fps"]),
                    float(cached["target_fps"]),
                )
                if expected != int(landmarks.shape[0]):
                    return False
            return True
    except Exception:
        return False


def extract_one(task: tuple) -> dict:
    """Extract one video.  Runs in a worker process when workers > 1."""
    video_name, video_path, cache_path, overwrite, target_fps, model_complexity = task
    cache_path = Path(cache_path)
    t0 = time.perf_counter()
    if not overwrite and _cache_ok(cache_path, target_fps, model_complexity):
        return {"video_name": video_name, "status": "skipped", "seconds": 0.0}

    try:
        import cv2
        from scrape_youtube_asl import create_holistic, extract_frame_landmarks
    except Exception as exc:  # missing optional dependency
        return {
            "video_name": video_name,
            "status": "failed",
            "error": f"missing extraction dependency: {exc}",
            "seconds": time.perf_counter() - t0,
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "video_name": video_name,
            "status": "failed",
            "error": f"could not open video: {video_path}",
            "seconds": time.perf_counter() - t0,
        }

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0

    try:
        holistic = create_holistic(model_complexity=model_complexity)
    except Exception as exc:
        cap.release()
        return {
            "video_name": video_name,
            "status": "failed",
            "error": f"could not initialise MediaPipe Holistic: {exc}",
            "seconds": time.perf_counter() - t0,
        }

    landmarks: list[np.ndarray] = []
    source_frames = 0
    next_target = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # The mapping target -> source frame is non-decreasing.  Process
            # every target frame that lands on this source frame (which also
            # handles target_fps > source_fps correctly).
            while True:
                target_source = source_frame_for_target(next_target, source_fps, target_fps)
                if target_source < source_frames:
                    raise RuntimeError(
                        f"target sampling fell behind: target {next_target} maps to "
                        f"source frame {target_source} < {source_frames}"
                    )
                if target_source != source_frames:
                    break
                landmarks.append(extract_frame_landmarks(frame, holistic))
                next_target += 1
            source_frames += 1
    except Exception as exc:
        return {
            "video_name": video_name,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": time.perf_counter() - t0,
        }
    finally:
        cap.release()
        holistic.close()

    if len(landmarks) < 2:
        return {
            "video_name": video_name,
            "status": "failed",
            "error": f"only {len(landmarks)} landmarks extracted",
            "seconds": time.perf_counter() - t0,
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp_path,
        landmarks=np.stack(landmarks, axis=0).astype(np.float32),
        source_fps=np.float32(source_fps),
        target_fps=np.float32(target_fps),
        source_frames=np.int64(source_frames),
        model_complexity=np.int64(model_complexity),
    )
    # Flush the compressed file before the atomic rename so a power loss leaves
    # either a complete cache or no cache, not a fully named but half-written one.
    with open(tmp_path, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp_path, cache_path)
    return {
        "video_name": video_name,
        "status": "ok",
        "frames": len(landmarks),
        "source_fps": source_fps,
        "seconds": time.perf_counter() - t0,
    }


def _parse_splits(text: str) -> list[str]:
    splits = [part.strip() for part in text.split(",") if part.strip()]
    if not splits:
        raise SystemExit("--splits must name at least one split")
    unknown = [s for s in splits if s not in SPLITS]
    if unknown:
        raise SystemExit(f"unknown split(s): {unknown}; choose from {list(SPLITS)}")
    return splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True,
                        help="How2Sign root containing raw_videos/ and the realigned CSVs")
    parser.add_argument("--cache-dir", required=True,
                        help="Directory for per-video landmark .npz caches")
    parser.add_argument("--splits", default=",".join(SPLITS),
                        help="Comma-separated splits (default: train,val,test)")
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS,
                        help="Extraction sampling rate (default: 15)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes (MediaPipe already uses threads; 1 is safe)")
    parser.add_argument("--model-complexity", type=int, choices=(0, 1, 2), default=1,
                        help="MediaPipe Holistic complexity (default: 1)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-extract even if a matching cache exists")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate caches for the selected videos and exit; 0 if all complete")
    parser.add_argument("--max-videos", type=int, default=None,
                        help="Extract at most this many videos per selected split")
    parser.add_argument("--video-names", nargs="+", default=None,
                        help="Optional explicit VIDEO_NAME list (ignores --max-videos)")
    parser.add_argument("--video-names-file", default=None,
                        help="Optional text file with one VIDEO_NAME per line "
                             "(safe for names beginning with '-')")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.target_fps <= 0:
        parser.error("--target-fps must be positive")

    data_dir = Path(args.data_dir).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    raw_dir = data_dir / "raw_videos"
    if not raw_dir.is_dir():
        raise SystemExit(f"raw_videos directory not found under {data_dir}")

    splits = _parse_splits(args.splits)
    csv_present = {s: (data_dir / f"how2sign_realigned_{s}.csv").is_file() for s in splits}
    if not all(csv_present.values()):
        missing = [s for s, ok in csv_present.items() if not ok]
        raise SystemExit(f"missing official CSV for split(s): {missing}")

    # Build the ordered video list and remember which split each belongs to.
    split_rows = []
    video_split: dict[str, str] = {}
    ordered_names: list[str] = []
    for split in splits:
        rows = read_realigned_csv(data_dir / f"how2sign_realigned_{split}.csv", split=split)
        split_rows.extend(rows)
        for row in rows:
            name = row["video_name"]
            if name not in video_split:
                video_split[name] = split
                ordered_names.append(name)

    explicit_names: list[str] = []
    if args.video_names:
        explicit_names.extend(args.video_names)
    if args.video_names_file:
        names_path = Path(args.video_names_file).expanduser().resolve()
        if not names_path.is_file():
            raise SystemExit(f"video-names-file not found: {names_path}")
        for line in names_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if name and not name.startswith("#"):
                explicit_names.append(name)

    if explicit_names:
        selected = list(dict.fromkeys(explicit_names))
        missing_names = [n for n in selected if n not in video_split]
        if missing_names:
            raise SystemExit(
                f"video name(s) not found in selected splits {splits}: {missing_names[:10]}"
            )
    else:
        selected = []
        for split in splits:
            names = [n for n in ordered_names if video_split[n] == split]
            if args.max_videos is not None:
                names = names[: args.max_videos]
            selected.extend(names)

    if not selected:
        raise SystemExit("no videos selected")

    if args.check_only:
        missing = [
            name for name in selected
            if not _cache_ok(cache_dir / cache_filename(name), args.target_fps, args.model_complexity)
        ]
        complete = len(selected) - len(missing)
        print(
            f"cache check: {complete}/{len(selected)} valid"
            + (f"; {len(missing)} missing/invalid" if missing else ""),
            flush=True,
        )
        for name in missing[:20]:
            print(f"  missing/invalid: {name}", flush=True)
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more", flush=True)
        return 0 if not missing else 1

    tasks = [
        (
            name,
            str(raw_dir / f"{name}.mp4"),
            str(cache_dir / cache_filename(name)),
            bool(args.overwrite),
            float(args.target_fps),
            int(args.model_complexity),
        )
        for name in selected
    ]

    print(
        f"Extracting {len(tasks)} video(s) at {args.target_fps:g} fps; "
        f"workers={args.workers}, cache={cache_dir}",
        flush=True,
    )
    t0 = time.perf_counter()
    results: list[dict] = []
    if args.workers == 1:
        for task in tqdm(tasks, desc="Extracting", unit="video"):
            results.append(extract_one(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(extract_one, task): task[0] for task in tasks}
            with tqdm(total=len(futures), desc="Extracting", unit="video") as bar:
                for future in as_completed(futures):
                    try:
                        results.append(future.result())
                    except Exception as exc:  # worker crashed
                        results.append({
                            "video_name": futures[future],
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                    bar.update(1)

    wall = time.perf_counter() - t0
    counts: dict[str, int] = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    frames = sum(int(r.get("frames", 0)) for r in results if r["status"] == "ok")
    print(
        f"Done in {wall:.1f}s: {counts}; newly extracted {frames} landmark frames",
        flush=True,
    )
    failures = [r for r in results if r["status"] == "failed"]
    for failure in failures[:20]:
        print(f"  FAILED {failure['video_name']}: {failure.get('error')}", flush=True)
    if len(failures) > 20:
        print(f"  ... and {len(failures) - 20} more failures", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
