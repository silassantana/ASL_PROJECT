"""Contract tests for the repaired landmark->text baseline pipeline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest
import torch
from torch import nn

from train_seq2seq import (
    ASLSeq2Seq,
    apply_visual_ablation,
    load_pretrained_encoder,
    main as train_main,
    measure_cross_attn_entropy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(relative_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FixedAttention(nn.Module):
    """Fake multi-head attention that records whether weights were requested."""

    def __init__(self, return_weights: bool = True):
        super().__init__()
        self.return_weights = return_weights
        self.need_weights_calls: list[bool] = []

    def forward(self, query, key, value, need_weights: bool = False):
        self.need_weights_calls.append(bool(need_weights))
        probs = torch.tensor([0.6, 0.3, 0.1], dtype=query.dtype)
        probs = probs.view(1, 1, -1).expand(query.size(0), query.size(1), -1)
        weights = probs if (need_weights and self.return_weights) else None
        return query, weights


class _FakeDecoderModel:
    def __init__(self, attention):
        self.decoder = SimpleNamespace(layers=[SimpleNamespace(multihead_attn=attention)])

    def eval(self):
        return self

    def encode(self, src, src_key_padding_mask=None):
        return src

    def decode(self, memory, dec_in, memory_key_padding_mask=None):
        attention = self.decoder.layers[0].multihead_attn
        query = torch.zeros(
            dec_in.size(0), dec_in.size(1), memory.size(2), dtype=memory.dtype,
        )
        attention(query, memory, memory, need_weights=False)
        return query


def _entropy_loader():
    src = torch.zeros(2, 3, 4)
    tgt = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    return [(
        src,
        tgt,
        torch.tensor([3, 3]),
        torch.tensor([5, 5]),
        torch.zeros(2, 3, dtype=torch.bool),
        ["a", "b"],
    )]


class TestEntropyDiagnostic:
    def test_forces_cross_attention_weights_and_measures_nonuniform_entropy(self):
        attention = _FixedAttention(return_weights=True)
        model = _FakeDecoderModel(attention)

        ratio = measure_cross_attn_entropy(model, _entropy_loader(), "cpu", n_batches=1)

        assert attention.need_weights_calls == [True], (
            "the diagnostic must force need_weights=True; PyTorch's decoder "
            "layer otherwise calls attention with need_weights=False"
        )
        assert 0.0 < ratio < 1.0

    def test_raises_if_no_weights_are_captured(self):
        model = _FakeDecoderModel(_FixedAttention(return_weights=False))
        with pytest.raises(RuntimeError, match="no attention weights"):
            measure_cross_attn_entropy(model, _entropy_loader(), "cpu", n_batches=1)


class TestVisualAblations:
    def test_zero_removes_all_visual_signal(self):
        src = torch.randn(2, 5, 4)
        lens = torch.tensor([3, 5])
        out = apply_visual_ablation(src, lens, "zero")
        assert torch.count_nonzero(out) == 0

    def test_shuffle_preserves_frames_and_padding(self):
        src = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
        lens = torch.tensor([4, 3])
        original = src.clone()
        generator = torch.Generator().manual_seed(0)
        out = apply_visual_ablation(src, lens, "shuffle", generator)

        for i, length in enumerate(lens.tolist()):
            assert not torch.equal(out[i, :length], src[i, :length])
            assert sorted(out[i, :length, 0].tolist()) == sorted(src[i, :length, 0].tolist())
            # padding is untouched
            assert torch.equal(out[i, length:], original[i, length:])

    def test_none_is_identity_and_bad_mode_raises(self):
        src = torch.randn(1, 2, 3)
        lens = torch.tensor([2])
        assert apply_visual_ablation(src, lens, "none") is src
        with pytest.raises(ValueError, match="unknown visual ablation"):
            apply_visual_ablation(src, lens, "not-a-mode")


class TestTrainerAndEvaluatorRoundtrip:
    def test_train_then_evaluate_writes_artifacts(self, toy_segment_h5, tmp_path):
        data = toy_segment_h5(n_train=6, n_val=3, seed=21)
        run_dir = tmp_path / "baseline"
        rc = train_main([
            "--data", str(data["path"]),
            "--save-dir", str(run_dir),
            "--epochs", "1",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--hidden-dim", "16",
            "--enc-layers", "1",
            "--dec-layers", "1",
            "--num-heads", "4",
            "--max-vocab", "20",
            "--warmup-epochs", "0",
            "--num-workers", "0",
            "--seed", "0",
        ])
        assert rc == 0

        metrics_path = run_dir / "metrics.json"
        best_path = run_dir / "best_checkpoint.pt"
        assert metrics_path.is_file()
        assert best_path.is_file()

        run_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert run_metrics["target_contract"] == "sos_body_eos"
        assert run_metrics["data"]["train_segments"] == 6
        assert run_metrics["data"]["val_segments"] == 3
        assert len(run_metrics["epochs"]) == 1
        val = run_metrics["epochs"][0]["val"]
        assert {"bleu", "bleu_1", "wer", "num_examples"} <= set(val)
        assert val["num_examples"] == 3
        assert run_metrics["best"]["epoch"] == 1

        checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        assert {
            "model_state", "vocab", "config", "source", "normalization",
            "data", "rng_state", "scaler_state",
        } <= set(checkpoint)
        assert checkpoint["config"]["max_tgt"] == 48
        assert checkpoint["config"]["max_src"] == 600
        assert len(checkpoint["normalization"]["mean"]) == 1629
        assert checkpoint["source"] == "train_seq2seq_baseline"
        assert checkpoint["data"]["train_segments"] == 6
        assert checkpoint["rng_state"]["numpy"][0] == "MT19937"

        evaluate_module = _load_script("scripts/evaluate_seq2seq.py", "evaluate_seq2seq_test")
        eval_path = tmp_path / "val_metrics.json"
        pred_path = tmp_path / "val_predictions.jsonl"
        eval_rc = evaluate_module.main([
            "--data", str(data["path"]),
            "--checkpoint", str(best_path),
            "--split", "val",
            "--metrics-out", str(eval_path),
            "--predictions-out", str(pred_path),
            "--batch-size", "2",
            "--n-examples", "0",
            "--device", "cpu",
        ])
        assert eval_rc == 0
        eval_metrics = json.loads(eval_path.read_text(encoding="utf-8"))
        assert eval_metrics["split"] == "val"
        assert eval_metrics["num_examples"] == 3
        assert eval_metrics["metrics"]["num_examples"] == 3
        assert eval_metrics["normalization_source"] == "checkpoint"
        assert eval_metrics["max_src"] == 600
        assert len(eval_metrics["normalization_sha256"]) == 64
        assert len(pred_path.read_text(encoding="utf-8").splitlines()) == 3

        # The inference CLI's checkpoint loader must accept the trainer artifact too.
        infer_module = _load_script("scripts/infer_landmarks.py", "infer_landmarks_test")
        loaded = infer_module.load_checkpoint(best_path)
        assert loaded["normalization"] == checkpoint["normalization"]
        model = infer_module.build_model(loaded, torch.device("cpu"))
        assert model.hidden_dim == 16

        # A changed H5 normalization must be rejected rather than silently
        # rescaling the inputs.
        with h5py.File(data["path"], "r+") as h5:
            h5["stats/mean"][:] += 1.0
        with pytest.raises(SystemExit, match="normalization differs"):
            evaluate_module.main([
                "--data", str(data["path"]),
                "--checkpoint", str(best_path),
                "--split", "val",
                "--batch-size", "2",
                "--n-examples", "0",
                "--device", "cpu",
            ])

    def test_resume_continues_training_and_history(self, toy_segment_h5, tmp_path):
        data = toy_segment_h5(n_train=4, n_val=2, seed=22)
        run_dir = tmp_path / "resume_baseline"
        common = [
            "--data", str(data["path"]),
            "--save-dir", str(run_dir),
            "--batch-size", "2",
            "--grad-accum", "1",
            "--hidden-dim", "16",
            "--enc-layers", "1",
            "--dec-layers", "1",
            "--num-heads", "4",
            "--max-vocab", "20",
            "--warmup-epochs", "0",
            "--num-workers", "0",
            "--seed", "0",
        ]
        assert train_main(common + ["--epochs", "1"]) == 0
        assert train_main(common + ["--epochs", "2", "--resume"]) == 0
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        assert len(metrics["epochs"]) == 2
        assert metrics["best"]["epoch"] in (1, 2)

    def test_pretrained_encoder_is_loaded_and_can_be_frozen(self, toy_segment_h5, tmp_path):
        data = toy_segment_h5(n_train=4, n_val=2, seed=23)
        donor = ASLSeq2Seq(
            vocab_size=len(data["vocab"]), input_dim=1629, hidden_dim=16,
            enc_layers=1, dec_layers=1, num_heads=4, dropout=0.0,
        )
        encoder_state = {k: v.detach().clone() for k, v in donor.encoder.state_dict().items()}
        encoder_path = tmp_path / "encoder.pt"
        torch.save(encoder_state, encoder_path)
        run_dir = tmp_path / "frozen_encoder_run"

        rc = train_main([
            "--data", str(data["path"]),
            "--save-dir", str(run_dir),
            "--epochs", "1",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--hidden-dim", "16",
            "--enc-layers", "1",
            "--dec-layers", "1",
            "--num-heads", "4",
            "--max-vocab", "20",
            "--warmup-epochs", "0",
            "--num-workers", "0",
            "--seed", "0",
            "--pretrained-encoder", str(encoder_path),
            "--freeze-encoder",
        ])
        assert rc == 0

        checkpoint = torch.load(
            run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=True,
        )
        init = checkpoint["config"]["encoder_init"]
        assert init["pretrained"] is True
        assert init["frozen"] is True
        assert init["sha256"] == hashlib.sha256(encoder_path.read_bytes()).hexdigest()
        for key, value in encoder_state.items():
            assert torch.equal(checkpoint["model_state"][f"encoder.{key}"], value)

        other = ASLSeq2Seq(
            vocab_size=len(data["vocab"]), input_dim=1629, hidden_dim=8,
            enc_layers=1, dec_layers=1, num_heads=4, dropout=0.0,
        )
        with pytest.raises(ValueError, match="incompatible"):
            load_pretrained_encoder(other, encoder_path)

        # A full pretraining checkpoint stores model_state_dict with the mask
        # head; that head is stripped before loading.
        full_path = tmp_path / "pretrain_checkpoint.pt"
        state_with_mask = {**encoder_state, "mask_head.0.weight": torch.zeros(1)}
        torch.save({"model_state_dict": state_with_mask, "epoch": 1}, full_path)
        fresh = ASLSeq2Seq(
            vocab_size=len(data["vocab"]), input_dim=1629, hidden_dim=16,
            enc_layers=1, dec_layers=1, num_heads=4, dropout=0.0,
        )
        load_pretrained_encoder(fresh, full_path)
        for key, value in encoder_state.items():
            assert torch.equal(fresh.encoder.state_dict()[key], value)
