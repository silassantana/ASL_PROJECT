"""Regression tests for the YouTube-ASL segment builder's timing contract."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from build_segment_h5 import build
from how2sign_data import POSE_DIM


def _write_pose_cache(path: Path, *, include_timing: bool = True) -> None:
    poses = np.zeros((30, POSE_DIM), dtype=np.float32)
    poses[:, 0] = np.arange(30, dtype=np.float32)
    payload = {
        "poses": poses,
        "caption": np.array("hello world"),
        "segments": np.array(json.dumps([
            {"start": 0.04, "end": 0.36, "text": "hello world"},
        ])),
    }
    if include_timing:
        payload.update({
            "target_fps": np.float32(15.0),
            "source_fps": np.float32(24.0),
            "source_frames": np.int64(48),
            "extracted_frames": np.int64(30),
            "truncated": np.bool_(True),
        })
    np.savez_compressed(path, **payload)


def test_builder_requires_timing_metadata(tmp_path):
    npz_dir = tmp_path / "poses"
    npz_dir.mkdir()
    _write_pose_cache(npz_dir / "old.npz", include_timing=False)

    with pytest.raises(ValueError, match="timing metadata"):
        build(npz_dir, tmp_path / "out.h5", 0.34, 0.25, 10.0, 1)


def test_builder_uses_half_open_time_grid(tmp_path):
    npz_dir = tmp_path / "poses"
    npz_dir.mkdir()
    for i in range(3):
        _write_pose_cache(npz_dir / f"vid{i}.npz")

    output = tmp_path / "out.h5"
    build(npz_dir, output, 0.34, 0.25, 10.0, 1)

    with h5py.File(output, "r") as f:
        assert int(f["train/n"][()]) == 2
        assert int(f["val/n"][()]) == 1
        clip = f["train/clips/0"][:]
        assert clip.shape == (5, POSE_DIM)
        # The clip must be frames 1..5 inclusive; the old floor-based code
        # produced frames 0..4.
        assert clip[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert f["train/texts/0"][()].decode() == "hello world"
