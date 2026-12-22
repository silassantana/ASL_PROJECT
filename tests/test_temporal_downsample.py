"""Tests for optional 4x temporal downsampling in the seq2seq encoder."""
from __future__ import annotations

import torch

from train_seq2seq import ASLSeq2Seq
from train_temporal_encoder import TemporalPoseEncoder


def test_temporal_downsample_propagates_mixed_length_masks():
    torch.manual_seed(0)
    enc = TemporalPoseEncoder(
        input_dim=12, hidden_dim=16, num_layers=1, num_heads=4,
        dropout=0.0, temporal_downsample=4,
    )
    x = torch.randn(3, 7, 12)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, :7] = False
    mask[1, :5] = False
    mask[2, :2] = False

    out_mask = enc.output_padding_mask(mask)
    assert out_mask.shape == (3, 2)
    assert out_mask.tolist() == [
        [False, False],
        [False, False],
        [False, True],
    ]
    memory = enc.encode(x, src_key_padding_mask=mask)
    assert memory.shape == (3, 2, 16)


def test_temporal_downsample_seq2seq_forward_and_greedy():
    torch.manual_seed(0)
    model = ASLSeq2Seq(
        vocab_size=20, input_dim=12, hidden_dim=16,
        enc_layers=1, dec_layers=1, num_heads=4,
        dropout=0.0, temporal_downsample=4,
    )
    src = torch.randn(3, 7, 12)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, :7] = False
    mask[1, :5] = False
    mask[2, :2] = False
    target = torch.randint(0, 20, (3, 5))

    logits = model(src, target, src_key_padding_mask=mask)
    assert logits.shape == (3, 5, 20)
    decoded = model.greedy_decode(src, src_key_padding_mask=mask, max_len=3)
    assert decoded.shape == (3, 3)
