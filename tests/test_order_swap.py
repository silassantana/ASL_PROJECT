"""Tests for the order-swap temporal-grounding control H5 builder."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import h5py
import numpy as np

from how2sign_data import clean_text

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_order_swap_h5.py"


def _module():
    spec = importlib.util.spec_from_file_location("make_order_swap_h5_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row_multiset(clip: np.ndarray) -> np.ndarray:
    return clip[np.lexsort(clip.T[::-1])]


def test_order_swap_pairs_have_identical_frame_multisets(toy_segment_h5, tmp_path):
    data = toy_segment_h5(n_train=10, n_val=2, seed=3)
    out_path = tmp_path / "order_swap.h5"
    info = _module().build_order_swap_h5(
        data["path"], out_path, pairs=2, val_pairs=1, pool_size=20,
    )
    assert info["pairs"] == 2
    assert info["val_pairs"] == 1

    with h5py.File(out_path, "r") as f:
        assert int(f["train/n"][()]) == 4
        assert int(f["val/n"][()]) == 2
        clips = [f[f"train/clips/{i}"][:] for i in range(4)]
        texts = [f[f"train/texts/{i}"][()].decode() for i in range(4)]
        assert np.array_equal(_row_multiset(clips[0]), _row_multiset(clips[1]))
        assert np.array_equal(_row_multiset(clips[2]), _row_multiset(clips[3]))
        assert not np.array_equal(clips[0], clips[1])

        meta = info["pair_meta"][0]
        a_text, b_text = (clean_text(t) for t in meta["captions"])
        assert texts[0] == clean_text(a_text + " " + b_text)
        assert texts[1] == clean_text(b_text + " " + a_text)
