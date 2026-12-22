"""Tests for canonical pose features, segment pretraining, contrastive grounding, and names file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py")

from extract_how2sign_poses import main as extract_main  # noqa: E402
from pose_features import canonical_feature_dim, canonicalize_poses  # noqa: E402
from train_contrastive import (  # noqa: E402
    encode_texts_hashed_bow,
    main as contrastive_main,
    multi_positive_infonce,
)
from train_seq2seq import ASLSeq2Seq, load_pretrained_encoder  # noqa: E402
from train_temporal_encoder import main as pretrain_main  # noqa: E402


def test_canonicalize_poses_centers_removes_pad_and_prevents_dropout_spikes():
    rng = np.random.RandomState(0)
    raw = np.zeros((10, 1629), dtype=np.float32)
    # Place shoulders at (0.4, 0.5, 0) and (0.6, 0.5, 0) -> center (0.5, 0.5), width 0.2
    raw[:, 33:36] = np.array([0.4, 0.5, 0.0], dtype=np.float32)
    raw[:, 36:39] = np.array([0.6, 0.5, 0.0], dtype=np.float32)
    # Left hand moves smoothly, then drops out at frame 5, returns at frame 6
    raw[:, 99:162] = rng.normal(0.5, 0.05, size=(10, 63)).astype(np.float32)
    raw[5, 99:162] = 0.0

    # Shifted copy should produce identical normalized coordinates
    shifted = raw.copy()
    shifted[:, 33:36] += np.array([0.15, -0.1, 0.0], dtype=np.float32)
    shifted[:, 36:39] += np.array([0.15, -0.1, 0.0], dtype=np.float32)
    shifted[:, 99:162] += np.tile(np.array([0.15, -0.1, 0.0], dtype=np.float32), 21)
    shifted[5, 99:162] = 0.0

    feat = canonicalize_poses(raw)
    feat_shifted = canonicalize_poses(shifted)
    assert feat.shape == (10, canonical_feature_dim())
    assert np.isfinite(feat).all()
    assert np.allclose(feat, feat_shifted, atol=1e-5)
    # Undetected left hand frame 5 has presence flag 0, zero pos, and zero vel on frames 5 and 6
    assert feat[5, -3] == 0.0
    assert feat[4, -3] == 1.0
    assert np.all(feat[5, 99:162] == 0.0)
    assert np.all(feat[5, 426 + 99 : 426 + 162] == 0.0)
    assert np.all(feat[6, 426 + 99 : 426 + 162] == 0.0)


def test_pretrain_segment_h5_loads_into_seq2seq(toy_segment_h5, tmp_path):
    data = toy_segment_h5(n_train=6, n_val=2, seed=7)
    out_dir = tmp_path / "mpm_seg"
    rc = pretrain_main([
        "--data", str(data["path"]),
        "--save-dir", str(out_dir),
        "--epochs", "1",
        "--batch-size", "2",
        "--grad-accum-steps", "1",
        "--hidden-dim", "16",
        "--num-layers", "1",
        "--num-heads", "4",
        "--max-frames", "40",
        "--warmup-epochs", "0",
    ])
    assert rc == 0
    enc_path = out_dir / "best_encoder_weights.pt"
    assert enc_path.is_file()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["h5_format"] == "segments"
    assert metrics["conv_kernel"] == 8

    # Default conv_kernel=8 must load strictly into ASLSeq2Seq
    seq = ASLSeq2Seq(
        vocab_size=20, input_dim=1629, hidden_dim=16,
        enc_layers=1, dec_layers=1, num_heads=4, dropout=0.0,
    )
    load_pretrained_encoder(seq, enc_path)


def test_contrastive_segment_h5_and_multi_positive_loss(toy_segment_h5, tmp_path):
    # Duplicate captions share positive mass instead of fighting each other
    logits = torch.eye(4) * 5.0
    loss = multi_positive_infonce(logits, ["hello", "hello", "bye", "thanks"])
    assert torch.isfinite(loss)

    embs = encode_texts_hashed_bow(["hello world", "goodbye friend"], dim=384)
    assert embs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0)

    data = toy_segment_h5(n_train=6, n_val=3, seed=9)
    # Add a small test split so real/zero/shuffle runs end-to-end
    with h5py.File(data["path"], "r+") as f:
        tgrp = f.create_group("test")
        cgrp = tgrp.create_group("clips")
        xgrp = tgrp.create_group("texts")
        for i in range(3):
            cgrp.create_dataset(str(i), data=f[f"val/clips/{i}"][:])
            xgrp.create_dataset(str(i), data=f[f"val/texts/{i}"][()])
        tgrp["n"] = 3

    out_dir = tmp_path / "contrastive"
    rc = contrastive_main([
        "--data", str(data["path"]),
        "--save-dir", str(out_dir),
        "--text-encoder", "hashed-bow",
        "--epochs", "1",
        "--batch-size", "3",
        "--hidden-dim", "16",
        "--embed-dim", "16",
        "--num-layers", "1",
        "--num-heads", "4",
        "--max-src", "40",
        "--warmup-epochs", "0",
        "--eval-test",
    ])
    assert rc == 0
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["test"]) == {"none", "zero", "shuffle"}
    assert "s2t_r1" in metrics["test"]["none"]
    seq = ASLSeq2Seq(
        vocab_size=20, input_dim=1629, hidden_dim=16,
        enc_layers=1, dec_layers=1, num_heads=4, dropout=0.0,
    )
    load_pretrained_encoder(seq, out_dir / "best_encoder_weights.pt")


def test_extract_video_names_file_accepts_hyphen_leading_names(tmp_path):
    data_dir = tmp_path / "how2sign"
    (data_dir / "raw_videos").mkdir(parents=True)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    csv_path = data_dir / "how2sign_realigned_train.csv"
    csv_path.write_text(
        "VIDEO_ID\tVIDEO_NAME\tSENTENCE_ID\tSENTENCE_NAME\tSTART_REALIGNED\tEND_REALIGNED\tSENTENCE\n"
        "v1\t-hyphenVideo-1-rgb_front\tv1_0\ts0\t0\t1.0\tHello world\n",
        encoding="utf-8",
    )
    names_file = tmp_path / "names.txt"
    names_file.write_text("# comment\n-hyphenVideo-1-rgb_front\n\n", encoding="utf-8")
    rc = extract_main([
        "--data-dir", str(data_dir),
        "--cache-dir", str(cache_dir),
        "--splits", "train",
        "--video-names-file", str(names_file),
        "--check-only",
    ])
    # Returns 1 because cache is missing, NOT argparse error 2!
    assert rc == 1
