"""CPU unit tests for the 207-dim RTMPose features and MoGloss-compatible translator."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from rtmpose_features import (
    FRAME_DIM,
    NUM_WHOLEBODY_POINTS,
    frame_features,
    hand_span,
    select_primary_person,
)
from scripts.translate_video import load_features_npz


class _DummyTokenizer:
    def batch_decode(self, ids, skip_special_tokens=True):
        return [f"tok_{int(row.numel())}" for row in ids]


def test_frame_features_shape_invariance_and_confidence_mask():
    rng = np.random.RandomState(0)
    kp = rng.uniform(0.2, 0.8, size=(12, NUM_WHOLEBODY_POINTS, 2)).astype(np.float32)
    sc = rng.uniform(0.5, 0.99, size=(12, NUM_WHOLEBODY_POINTS)).astype(np.float32)
    # Mark one hand point low-confidence; it must be zeroed
    sc[3, 95] = 0.1

    feat = frame_features(kp, sc)
    assert feat.shape == (12, FRAME_DIM)
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()

    # Translation invariance
    feat_shift = frame_features(kp + np.array([0.1, -0.05], dtype=np.float32), sc)
    assert np.allclose(feat, feat_shift, atol=1e-5)

    # Low-confidence left-hand point index 95 -> offset 4 in left hand (after 27 body dims)
    lh_start = 27 + 4 * 3
    assert np.all(feat[3, lh_start : lh_start + 3] == 0.0)


def test_select_primary_person_and_hand_span():
    kp = np.zeros((2, NUM_WHOLEBODY_POINTS, 2), dtype=np.float32)
    kp[1] = 1.0
    sc = np.zeros((2, NUM_WHOLEBODY_POINTS), dtype=np.float32)
    sc[1] = 0.9
    pk, ps = select_primary_person(kp, sc)
    assert np.all(pk == 1.0)
    assert np.all(ps == 0.9)

    seq_sc = np.zeros((10, NUM_WHOLEBODY_POINTS), dtype=np.float32)
    seq_sc[4:6, 91:112] = 0.8
    assert hand_span(seq_sc, thr=0.3, margin=1) == (3, 7)


def test_mogloss_translator_forward_generate_and_ablation():
    transformers = pytest.importorskip("transformers")
    from mogloss_translator import MoGlossTranslator, ablate_features, translate_features

    t5_cfg = transformers.T5Config(
        vocab_size=32,
        d_model=16,
        d_ff=32,
        num_layers=1,
        num_heads=2,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    model = MoGlossTranslator(din=FRAME_DIM, d=16, layers=1, heads=2, max_len=32, t5_config=t5_cfg)
    model.eval()
    x = torch.randn(2, 8, FRAME_DIM)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[1, 5:] = False
    labels = torch.tensor([[3, 4, 1, -100], [5, 1, -100, -100]])

    loss = model(x, mask, labels)
    assert torch.isfinite(loss)

    tok = _DummyTokenizer()
    feats = np.random.RandomState(1).randn(10, FRAME_DIM).astype(np.float32)
    out = translate_features(model, tok, feats, "cpu", num_beams=1, max_new_tokens=4)
    assert isinstance(out, str) and out.startswith("tok_")

    z = ablate_features(feats, "zero")
    assert np.count_nonzero(z) == 0
    s = ablate_features(feats, "shuffle", seed=0)
    assert not np.array_equal(s, feats)
    assert np.allclose(np.sort(s[:, 0]), np.sort(feats[:, 0]))
    with pytest.raises(ValueError, match="unknown visual ablation"):
        ablate_features(feats, "bad")


def test_load_features_npz_accepts_both_schemas(tmp_path):
    feats = np.zeros((5, FRAME_DIM), dtype=np.float32)
    p1 = tmp_path / "f.npz"
    np.savez(p1, features=feats)
    assert load_features_npz(p1).shape == (5, FRAME_DIM)

    p2 = tmp_path / "raw.npz"
    np.savez(
        p2,
        keypoints=np.zeros((5, NUM_WHOLEBODY_POINTS, 2), dtype=np.float32),
        scores=np.ones((5, NUM_WHOLEBODY_POINTS), dtype=np.float32),
    )
    assert load_features_npz(p2).shape == (5, FRAME_DIM)
