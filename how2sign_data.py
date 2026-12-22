"""Shared, dependency-light helpers for the How2Sign local pipeline.

The official How2Sign CSVs are tab-separated despite their ``.csv`` suffix.
They refer to videos by ``VIDEO_NAME`` (the filename stem under ``raw_videos``).

A subtle point this module fixes for the new pipeline: frames must be sampled on
an exact time grid (target frame ``k`` occurs at ``k / target_fps`` seconds), not
with an integer source-frame stride that is then treated as ``target_fps``.  The
latter misaligns clips for 24 fps videos (How2Sign's standard frame rate).

These helpers deliberately import only numpy/stdlib so they can be tested and
used without OpenCV or MediaPipe installed.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
DEFAULT_TARGET_FPS = 15.0
POSE_LANDMARKS = 543
POSE_DIM = 1629

_REQUIRED_COLUMNS = {
    "VIDEO_ID",
    "VIDEO_NAME",
    "SENTENCE_ID",
    "SENTENCE_NAME",
    "START_REALIGNED",
    "END_REALIGNED",
    "SENTENCE",
}


def _mojibake_score(text: str) -> int:
    return sum(text.count(ch) for ch in ("\u00e2", "\u00c3", "\u00c2", "\ufffd"))


def _repair_utf8_mojibake(text: str) -> str:
    """Undo the cp1252/latin-1 decoding damage found in upstream How2Sign text.

    Some official How2Sign captions contain UTF-8 bytes that were decoded as
    latin-1/cp1252 and re-encoded (for example ``Iâ€™m`` instead of ``I’m``).
    Round-trip those strings back through UTF-8 when that reduces the mojibake
    markers; leave ordinary accented text alone.
    """
    if not any(ch in text for ch in ("\u00e2", "\u00c3", "\u00c2")):
        return text
    before = _mojibake_score(text)
    for encoding in ("latin1", "cp1252"):
        try:
            repaired = text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if repaired != text and _mojibake_score(repaired) < before:
            return repaired
    return text


def clean_text(text: str | None) -> str:
    """Collapse whitespace and repair known encoding damage in references."""
    if text is None:
        return ""
    text = _repair_utf8_mojibake(str(text))
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip()


def read_realigned_csv(csv_path: str | Path, split: str | None = None) -> list[dict]:
    """Read one official realigned CSV, skipping empty/zero-length rows."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"{path}: no header row")
        missing = _REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"{path}: expected tab-separated columns {sorted(_REQUIRED_COLUMNS)}; "
                f"missing {sorted(missing)}. Is this the official realigned CSV?"
            )
        rows: list[dict] = []
        for raw in reader:
            video_name = clean_text(raw.get("VIDEO_NAME"))
            text = clean_text(raw.get("SENTENCE"))
            if not video_name or not text:
                continue
            try:
                start = float(raw["START_REALIGNED"])
                end = float(raw["END_REALIGNED"])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
                continue
            rows.append({
                "split": split or path.stem,
                "video_id": clean_text(raw.get("VIDEO_ID")),
                "video_name": video_name,
                "sentence_id": clean_text(raw.get("SENTENCE_ID")),
                "sentence_name": clean_text(raw.get("SENTENCE_NAME")),
                "start": start,
                "end": end,
                "text": text,
            })
    return rows


def group_by_video(rows: list[dict]) -> dict[str, list[dict]]:
    """Group rows by ``video_name`` preserving first-seen order."""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["video_name"], []).append(row)
    return grouped


def source_frame_for_target(
    target_index: int, source_fps: float, target_fps: float = DEFAULT_TARGET_FPS,
) -> int:
    """Nearest source frame to target time ``target_index / target_fps`` seconds."""
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive")
    return int(math.floor(target_index * float(source_fps) / float(target_fps) + 0.5))


def time_to_frame(seconds: float, target_fps: float = DEFAULT_TARGET_FPS) -> int:
    """Round a time in seconds to the nearest target-grid frame index."""
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    return int(math.floor(float(seconds) * float(target_fps) + 0.5))


def expected_target_frames(
    n_source_frames: int, source_fps: float, target_fps: float,
) -> int:
    """Number of output frames the time-grid sampler produces for a source video.

    This is the count of target indices ``k >= 0`` for which
    ``source_frame_for_target(k, source_fps, target_fps) < n_source_frames``.
    It is used to validate a cached video after an interrupted run.
    """
    if n_source_frames <= 0:
        return 0
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive")
    # k * source_fps / target_fps + 0.5 < n_source_frames
    return max(0, int(math.ceil((float(n_source_frames) - 0.5) * float(target_fps) / float(source_fps))))


def slice_clip(
    poses: np.ndarray,
    start_s: float,
    end_s: float,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> np.ndarray:
    """Slice ``[T, ...]`` poses to the half-open interval ``[start, end)`` seconds."""
    f0, f1 = clip_frame_range(start_s, end_s, target_fps)
    f0 = min(max(f0, 0), len(poses))
    f1 = min(max(f1, f0), len(poses))
    return poses[f0:f1]


def clip_frame_range(
    start_s: float,
    end_s: float,
    target_fps: float = DEFAULT_TARGET_FPS,
) -> tuple[int, int]:
    """Return target-frame bounds for the half-open interval ``[start, end)``.

    Target frame ``k`` represents time ``k / target_fps``.  It belongs to the
    clip when ``start_s <= k / target_fps < end_s``, hence the ceiling bounds.
    The small epsilon keeps values such as ``0.3 * 15`` from being rounded up
    because of binary floating-point representation.
    """
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    eps = 1e-6
    f0 = max(0, math.ceil(float(start_s) * target_fps - eps))
    f1 = max(0, math.ceil(float(end_s) * target_fps - eps))
    return f0, max(f0, f1)


def add_motion_features(landmarks: np.ndarray) -> np.ndarray:
    """``[T, 543]`` positions -> ``[T, 1629]`` position + velocity + acceleration."""
    finite = np.asarray(landmarks, dtype=np.float32)
    velocity = np.zeros_like(finite)
    velocity[1:] = finite[1:] - finite[:-1]
    acceleration = np.zeros_like(finite)
    acceleration[1:] = velocity[1:] - velocity[:-1]
    return np.concatenate([finite, velocity, acceleration], axis=1)


def cache_filename(video_name: str) -> str:
    return f"{video_name}.npz"
