"""Tests for the How2Sign-specific pose/H5 helpers (no MediaPipe needed)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from build_how2sign_h5 import build  # noqa: E402
from extract_how2sign_poses import _cache_ok  # noqa: E402
from how2sign_data import (  # noqa: E402
    add_motion_features,
    clean_text,
    clip_frame_range,
    expected_target_frames,
    group_by_video,
    read_realigned_csv,
    slice_clip,
    source_frame_for_target,
    time_to_frame,
)

COLUMNS = [
    "VIDEO_ID", "VIDEO_NAME", "SENTENCE_ID", "SENTENCE_NAME",
    "START_REALIGNED", "END_REALIGNED", "SENTENCE",
]


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(row)


def _rows_for(video_id, video_name, segments):
    rows = []
    for i, (start, end, text) in enumerate(segments):
        rows.append([
            video_id, video_name, f"{video_id}_{i}", f"{video_name}_{i}",
            start, end, text,
        ])
    return rows


def _write_cache(
    path, n_frames, target_fps=15.0, source_fps=24.0, source_frames=None, model_complexity=1,
):
    rng = np.random.RandomState(0)
    landmarks = rng.randn(n_frames, 543).astype(np.float32)
    if source_frames is None:
        source_frames = int(round(n_frames * source_fps / target_fps))
    np.savez_compressed(
        path,
        landmarks=landmarks,
        source_fps=np.float32(source_fps),
        target_fps=np.float32(target_fps),
        source_frames=np.int64(source_frames),
        model_complexity=np.int64(model_complexity),
    )


class TestSharedHelpers:
    def test_read_realigned_csv_is_tab_delimited_and_skips_bad_rows(self, tmp_path):
        path = tmp_path / "how2sign_realigned_train.csv"
        _write_csv(path, [
            ["vid1", "vid1-1-rgb_front", "vid1_0", "s0", 0, 1.0, "Hello, world!"],
            ["vid1", "vid1-1-rgb_front", "vid1_1", "s1", 1.0, 1.0, "zero duration"],
            ["vid1", "", "vid1_1", "s1", 1, 2, "no video"],
            ["vid1", "vid1-1-rgb_front", "vid1_2", "s2", 2, 3, "   "],
        ])
        rows = read_realigned_csv(path, split="train")
        assert len(rows) == 1
        assert rows[0]["text"] == "Hello, world!"
        assert rows[0]["video_name"] == "vid1-1-rgb_front"
        assert rows[0]["split"] == "train"

    def test_time_grid_is_exact_for_24fps_source(self):
        # 24 -> 15 fps: target times k/15 map to source frames round(k * 24/15)
        indices = [source_frame_for_target(k, 24.0, 15.0) for k in range(10)]
        assert indices == [0, 2, 3, 5, 6, 8, 10, 11, 13, 14]
        assert time_to_frame(0.1, 15.0) == 2  # 1.5 rounds to 2
        assert time_to_frame(0.5, 15.0) == 8  # 7.5 rounds to 8

    def test_slice_clip_uses_timestamp_grid_and_clamps(self):
        poses = np.arange(60).reshape(30, 2)
        assert np.array_equal(slice_clip(poses, 0.0, 1.0, 15.0), poses[0:15])
        assert np.array_equal(slice_clip(poses, 0.1, 0.5, 15.0), poses[2:8])
        assert np.array_equal(slice_clip(poses, -1.0, 100.0, 15.0), poses)
        assert len(slice_clip(poses, 2.0, 2.0, 15.0)) == 0
        # Non-tie boundaries must not drop the frame at 0.333 s or include t=0.
        assert np.array_equal(slice_clip(poses, 0.04, 0.36, 15.0), poses[1:6])
        assert clip_frame_range(0.04, 0.36, 15.0) == (1, 6)

    def test_add_motion_features_shapes_and_values(self):
        landmarks = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]], dtype=np.float32)
        out = add_motion_features(landmarks)
        assert out.shape == (3, 6)
        assert np.allclose(out[:, :2], landmarks)
        position = out[:, :2]
        velocity = out[:, 2:4]
        acceleration = out[:, 4:6]
        assert np.allclose(velocity[1:], np.diff(position, axis=0))
        assert np.allclose(acceleration[1:], np.diff(velocity, axis=0))

    def test_clean_and_group_by_video_preserve_order(self):
        rows = [
            {"video_name": "a", "text": "x"},
            {"video_name": "b", "text": "y"},
            {"video_name": "a", "text": "z"},
        ]
        assert list(group_by_video(rows)) == ["a", "b"]
        assert len(group_by_video(rows)["a"]) == 2
        assert clean_text("  hi\tthere\n") == "hi there"

    def test_clean_text_repairs_upstream_mojibake_and_curly_apostrophes(self):
        original = "I’m sorry, don’t forget."
        expected = "I'm sorry, don't forget."
        assert clean_text(original) == expected
        for encoding in ("latin1", "cp1252"):
            mangled = original.encode("utf-8").decode(encoding)
            assert clean_text(mangled) == expected
        assert clean_text("café") == "café"

    @pytest.mark.parametrize("source_fps", [24.0, 25.0, 29.97, 30.0])
    def test_expected_target_frames_matches_brute_force(self, source_fps):
        for n_source in (1, 2, 24, 25, 100, 1761):
            expected = 0
            while source_frame_for_target(expected, source_fps, 15.0) < n_source:
                expected += 1
            assert expected_target_frames(n_source, source_fps, 15.0) == expected

    def test_cache_validation_accepts_valid_cache_and_rejects_damage(self, tmp_path):
        good = tmp_path / "good.npz"
        _write_cache(good, n_frames=30)
        assert _cache_ok(good, 15.0) is True
        assert _cache_ok(good, 15.0, model_complexity=2) is False

        # wrong target fps
        wrong_fps = tmp_path / "wrong_fps.npz"
        _write_cache(wrong_fps, n_frames=30, target_fps=12.0)
        assert _cache_ok(wrong_fps, 15.0) is False

        # frame count does not match the time grid for the recorded source
        wrong_count = tmp_path / "wrong_count.npz"
        _write_cache(wrong_count, n_frames=30, source_frames=100)
        assert _cache_ok(wrong_count, 15.0) is False

        # wrong feature width
        rng = np.random.RandomState(0)
        bad_shape = tmp_path / "bad_shape.npz"
        np.savez_compressed(
            bad_shape,
            landmarks=rng.randn(30, 542).astype(np.float32),
            source_fps=np.float32(24.0),
            target_fps=np.float32(15.0),
            source_frames=np.int64(48),
        )
        assert _cache_ok(bad_shape, 15.0) is False

        # non-finite values
        bad_values = tmp_path / "bad_values.npz"
        arr = np.zeros((30, 543), dtype=np.float32)
        arr[0, 0] = np.nan
        np.savez_compressed(
            bad_values,
            landmarks=arr,
            source_fps=np.float32(24.0),
            target_fps=np.float32(15.0),
            source_frames=np.int64(48),
        )
        assert _cache_ok(bad_values, 15.0) is False

        # truncated / corrupt file
        corrupt = tmp_path / "corrupt.npz"
        corrupt.write_bytes(b"PK\x03\x04 not a complete npz")
        assert _cache_ok(corrupt, 15.0) is False

        # missing file
        assert _cache_ok(tmp_path / "missing.npz", 15.0) is False


class TestBuildHow2SignH5:
    def test_build_preserves_official_splits_and_writes_stats(self, tmp_path):
        data_dir = tmp_path / "data"
        cache_dir = tmp_path / "cache"
        data_dir.mkdir()
        cache_dir.mkdir()

        train_rows = (
            _rows_for("A", "A-1-rgb_front", [(0.0, 1.0, "first clip"), (1.0, 2.0, "second clip")])
            + _rows_for("B", "B-1-rgb_front", [(0.0, 1.0, "third clip")])
        )
        val_rows = _rows_for("C", "C-1-rgb_front", [(0.0, 1.0, "val clip")])
        test_rows = _rows_for("D", "D-1-rgb_front", [(0.0, 1.0, "test clip")])
        _write_csv(data_dir / "how2sign_realigned_train.csv", train_rows)
        _write_csv(data_dir / "how2sign_realigned_val.csv", val_rows)
        _write_csv(data_dir / "how2sign_realigned_test.csv", test_rows)

        for name in ("A-1-rgb_front", "B-1-rgb_front"):
            _write_cache(cache_dir / f"{name}.npz", 45)
        for name in ("C-1-rgb_front", "D-1-rgb_front"):
            _write_cache(cache_dir / f"{name}.npz", 30)

        output = tmp_path / "how2sign.h5"
        summary = build(data_dir, cache_dir, output)

        assert output.is_file()
        assert summary["target_fps"] == 15.0
        assert summary["splits"]["train"]["segments"] == 3
        assert summary["splits"]["val"]["segments"] == 1
        assert summary["splits"]["test"]["segments"] == 1
        assert summary["missing_cache"] == 0

        with h5py.File(output, "r") as f:
            assert f.attrs["source"] == "how2sign"
            assert f.attrs["target_fps"] == 15.0
            assert int(f["train/n"][()]) == 3
            assert int(f["val/n"][()]) == 1
            assert int(f["test/n"][()]) == 1
            assert f["train/clips/0"].shape == (15, 1629)
            assert f["train/clips/0"].dtype == np.float32
            assert f["train/texts/0"][()].decode() == "first clip"
            assert f["train/video_names/0"][()].decode() == "A-1-rgb_front"
            assert f["train/texts/1"][()].decode() == "second clip"
            assert f["train/clips/2"].shape == (15, 1629)
            assert f["val/texts/0"][()].decode() == "val clip"
            assert f["test/texts/0"][()].decode() == "test clip"
            assert f["stats/mean"].shape == (1629,)
            assert f["stats/std"].shape == (1629,)
            assert np.isfinite(f["stats/mean"][:]).all()
            assert (f["stats/std"][:] > 0).all()

    def test_build_reports_missing_caches(self, tmp_path):
        data_dir = tmp_path / "data"
        cache_dir = tmp_path / "cache"
        data_dir.mkdir()
        cache_dir.mkdir()
        _write_csv(
            data_dir / "how2sign_realigned_train.csv",
            _rows_for("A", "A-1-rgb_front", [(0.0, 1.0, "present clip")])
            + _rows_for("B", "B-1-rgb_front", [(0.0, 1.0, "missing cache clip")]),
        )
        _write_csv(data_dir / "how2sign_realigned_val.csv", [])
        _write_csv(data_dir / "how2sign_realigned_test.csv", [])
        _write_cache(cache_dir / "A-1-rgb_front.npz", 15)

        output = tmp_path / "how2sign.h5"
        summary = build(data_dir, cache_dir, output, splits=["train", "val"])
        assert summary["missing_cache"] == 1
        assert summary["splits"]["train"]["segments"] == 1

        with h5py.File(output, "r") as f:
            assert int(f["train/n"][()]) == 1
            assert int(f["val/n"][()]) == 0
