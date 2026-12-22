#!/usr/bin/env python3
"""
Seq2seq baseline trainer on segment-level pose -> English pairs.

The file keeps its historical name for link stability.  It now trains a real
(small) baseline rather than only measuring attention entropy:

* targets are wrapped with ``<sos>``/``<eos>`` and teacher-forced;
* validation reports SacreBLEU (BLEU-4 / BLEU-1) and WER to ``metrics.json``;
* checkpoints follow the ``scripts/smoke_train.py`` contract
  (``model_state``, ``vocab``, ``config``, ``source``) so the inference CLI
  can load them;
* the training mean/std are stored with the checkpoint for inference.

The historical cross-attention entropy ratio is still printed as a diagnostic,
but it is not the objective and not a quality metric.

Usage:
  python train_seq2seq.py \
    --data youtube_asl_segments.h5 \
    --save-dir checkpoints_seq2seq_baseline \
    --epochs 10

On Modal:
  modal run modal_baseline.py::train_entry --epochs 3
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

# Reuse the encoder from train_temporal_encoder.py
sys.path.insert(0, str(Path(__file__).parent))
from asl_metrics import compute_metrics, ensure_metrics_available, normalize_text
from train_temporal_encoder import TemporalPoseEncoder, BucketBatchSampler


# ---------------------------------------------------------------------------
# Vocabulary (word-level, built from training texts)
# ---------------------------------------------------------------------------

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ["<pad>", "<sos>", "<eos>", "<unk>"]
POSE_DIM = 1629


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()


def build_vocab(texts: list[str], max_vocab: int = 4000) -> dict[str, int]:
    counts = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {s: i for i, s in enumerate(SPECIAL)}
    for word, _ in counts.most_common(max_vocab - len(SPECIAL)):
        vocab[word] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(t, UNK) for t in tokenize(text)]


def encode_target(text: str, vocab: dict[str, int], max_tokens: int = 48) -> list[int]:
    """Encode a target sentence as ``<sos> body <eos>``, truncated to ``max_tokens``."""
    if max_tokens < 2:
        raise ValueError(f"max_tgt_tokens must be at least 2 (got {max_tokens})")
    body = encode(text, vocab)[: max_tokens - 2]
    return [SOS, *body, EOS]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SegmentDataset(Dataset):
    def __init__(self, h5_path: str, split: str, vocab: dict[str, int],
                 max_src_frames: int = 600, max_tgt_tokens: int = 64,
                 mean=None, std=None):
        self.h5_path = h5_path
        self.split = split
        self.vocab = vocab
        self.max_src = max_src_frames
        self.max_tgt = max_tgt_tokens
        if self.max_tgt < 2:
            raise ValueError(f"max_tgt_tokens must be at least 2 (got {max_tgt_tokens})")
        self.mean = mean
        self.std = std
        self._h5 = None

        with h5py.File(h5_path, "r") as f:
            self.n = int(f[f"{split}/n"][()])

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        self._open()
        clip = self._h5[f"{self.split}/clips/{idx}"][:self.max_src].astype(np.float32)
        text = self._h5[f"{self.split}/texts/{idx}"][()].decode("utf-8")

        if self.mean is not None:
            clip = np.clip((clip - self.mean) / self.std, -10.0, 10.0)

        tokens = encode_target(text, self.vocab, self.max_tgt)
        return (
            torch.from_numpy(clip),
            torch.tensor(tokens, dtype=torch.long),
            text,
        )


def collate_fn(batch):
    clips, token_seqs, texts = zip(*batch)
    src_lens = [c.shape[0] for c in clips]
    tgt_lens = [len(t) for t in token_seqs]
    T_max = max(src_lens)
    L_max = max(tgt_lens)
    D = clips[0].shape[1]
    B = len(clips)

    src = torch.zeros(B, T_max, D)
    src_pad = torch.ones(B, T_max, dtype=torch.bool)   # True = padding
    for i, (c, sl) in enumerate(zip(clips, src_lens)):
        src[i, :sl] = c
        src_pad[i, :sl] = False

    tgt = torch.zeros(B, L_max, dtype=torch.long)
    for i, (t, ll) in enumerate(zip(token_seqs, tgt_lens)):
        tgt[i, :ll] = t

    return src, tgt, torch.tensor(src_lens), torch.tensor(tgt_lens), src_pad, list(texts)


# ---------------------------------------------------------------------------
# Model: encoder + decoder
# ---------------------------------------------------------------------------

class ASLSeq2Seq(nn.Module):
    def __init__(self, vocab_size: int, input_dim: int = 1629,
                 hidden_dim: int = 256, enc_layers: int = 4, dec_layers: int = 3,
                 num_heads: int = 8, dropout: float = 0.1, max_len: int = 8192,
                 temporal_downsample: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.temporal_downsample = temporal_downsample

        self.encoder = TemporalPoseEncoder(
            input_dim=input_dim, hidden_dim=hidden_dim,
            num_layers=enc_layers, num_heads=num_heads,
            dropout=dropout, max_len=max_len,
            temporal_downsample=temporal_downsample,
        )
        # Remove the pretraining head — not used in seq2seq
        del self.encoder.mask_head

        self.tgt_embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD)
        self.tgt_pos   = nn.Embedding(512, hidden_dim)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tgt_embed.weight, std=0.02)
        nn.init.normal_(self.tgt_pos.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def encode(self, src, src_key_padding_mask=None):
        return self.encoder.encode(src, src_key_padding_mask=src_key_padding_mask)

    def memory_padding_mask(self, src_key_padding_mask):
        return self.encoder.output_padding_mask(src_key_padding_mask)

    def decode(self, memory, tgt, memory_key_padding_mask=None):
        B, L = tgt.shape
        pos = torch.arange(L, device=tgt.device).unsqueeze(0)
        tgt_emb = self.tgt_embed(tgt) + self.tgt_pos(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(L, device=tgt.device)
        tgt_pad = (tgt == PAD)
        out = self.decoder(
            tgt_emb, memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out_proj(out)

    def forward(self, src, tgt, src_key_padding_mask=None):
        memory = self.encode(src, src_key_padding_mask)
        return self.decode(
            memory, tgt,
            memory_key_padding_mask=self.memory_padding_mask(src_key_padding_mask),
        )

    @torch.no_grad()
    def greedy_decode(self, src, src_key_padding_mask=None, max_len: int = 40):
        B = src.size(0)
        memory = self.encode(src, src_key_padding_mask)
        memory_mask = self.memory_padding_mask(src_key_padding_mask)
        ys = torch.full((B, 1), SOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits = self.decode(memory, ys, memory_key_padding_mask=memory_mask)
            next_tok = logits[:, -1, :].argmax(-1)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            done |= (next_tok == EOS)
            if done.all():
                break
        return ys[:, 1:]   # strip SOS


# ---------------------------------------------------------------------------
# Cross-attention entropy diagnostic
# ---------------------------------------------------------------------------

def _force_attention_weights(module, args, kwargs):
    """Make ``nn.TransformerDecoderLayer`` return its cross-attention weights.

    PyTorch's decoder layer calls cross-attention with ``need_weights=False``
    for speed.  Hooking the module alone therefore captures ``None`` and the
    historical implementation silently fell back to ``1.0``.  A forward pre-hook
    turns the weights on for this diagnostic only.
    """
    kwargs["need_weights"] = True
    return args, kwargs


@torch.no_grad()
def measure_cross_attn_entropy(model: ASLSeq2Seq, loader: DataLoader,
                                device, n_batches: int = 20) -> float:
    """
    Hooks into the first decoder layer's cross-attention to measure how
    peaked (vs uniform) the attention distribution is.

    Entropy ratio = mean_entropy / log(src_len)
      → 1.0: uniform attention (a warning sign, not proof of ignoring input)
      → 0.0: perfectly peaked (one encoder position)

    Cross-attention is forced to return weights (see
    ``_force_attention_weights``).  If no weights can be captured this raises
    instead of reporting a misleading 1.0.
    """
    model.eval()
    entropies = []
    attn_weights = []

    def hook(module, input, output):
        # output[1] is attn_weight [B, tgt_len, src_len] when need_weights=True
        if output[1] is not None:
            attn_weights.append(output[1].detach().cpu())

    # Hook the first decoder layer's multihead cross-attention.  The pre-hook
    # is essential: the decoder layer normally asks for no weights.
    first_dec = model.decoder.layers[0]
    pre_handle = first_dec.multihead_attn.register_forward_pre_hook(
        _force_attention_weights, with_kwargs=True
    )
    handle = first_dec.multihead_attn.register_forward_hook(hook)

    try:
        batches_done = 0
        for src, tgt, src_lens, tgt_lens, src_pad, _ in loader:
            if batches_done >= n_batches:
                break
            src = src.to(device)
            tgt = tgt.to(device)
            src_pad = src_pad.to(device)

            memory = model.encode(src, src_key_padding_mask=src_pad)
            memory_mask = (
                model.memory_padding_mask(src_pad)
                if hasattr(model, "memory_padding_mask")
                else src_pad
            )
            dec_in = tgt[:, :-1]
            if dec_in.shape[1] == 0:
                continue

            attn_weights.clear()
            _ = model.decode(memory, dec_in, memory_key_padding_mask=memory_mask)

            if attn_weights:
                w = attn_weights[0]   # [B, tgt_len, src_len]
                # Entropy per query position
                w = w.clamp(min=1e-9)
                ent = -(w * w.log()).sum(-1)   # [B, tgt_len]
                # Normalise by log(memory length) per sample
                memory_lengths = (
                    (~memory_mask).sum(dim=1)
                    if memory_mask is not None
                    else src_lens
                )
                for b in range(w.shape[0]):
                    sl = int(memory_lengths[b].item())
                    max_ent = math.log(max(sl, 2))
                    # Only non-padding query positions
                    tl = int(tgt_lens[b].item()) - 1
                    if tl > 0:
                        ratio = (ent[b, :tl] / max_ent).mean().item()
                        entropies.append(ratio)

            batches_done += 1
    finally:
        handle.remove()
        pre_handle.remove()

    if not entropies:
        raise RuntimeError(
            "cross-attention entropy: no attention weights were captured; "
            "refusing to return the misleading fallback value 1.0"
        )
    return float(np.mean(entropies))


# ---------------------------------------------------------------------------
# Checkpoint contract and inference helpers
# ---------------------------------------------------------------------------

MODEL_CONFIG_KEYS = (
    "hidden_dim",
    "enc_layers",
    "dec_layers",
    "num_heads",
    "input_features",
    "max_tgt",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pretrained_encoder(model: ASLSeq2Seq, path: str | Path) -> None:
    """Load pretrained TemporalPoseEncoder weights into ``model.encoder``.

    Accepts either ``best_encoder_weights.pt`` from
    ``train_temporal_encoder.py`` or a full pretraining checkpoint whose
    ``model_state_dict`` includes the mask head.  The mask head is ignored.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"pretrained encoder not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"{path} is not an encoder state dict")
    state = {k: v for k, v in state.items() if not k.startswith("mask_head.")}
    try:
        model.encoder.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"pretrained encoder {path} is incompatible with the model configuration: {exc}"
        ) from exc


def load_checkpoint(checkpoint_path: str | Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint produced by the baseline trainer.

    Uses ``weights_only=True`` so a shared checkpoint cannot execute arbitrary
    pickle code.  Checkpoints contain tensors and primitive containers only.
    """
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a checkpoint dict (got {type(checkpoint).__name__})")
    missing = [key for key in ("model_state", "vocab", "config") if key not in checkpoint]
    if missing:
        raise ValueError(f"{path} is missing checkpoint keys: {', '.join(missing)}")
    return checkpoint


def build_model_from_checkpoint(
    checkpoint: dict,
    device: str | torch.device = "cpu",
    dropout: float = 0.0,
) -> ASLSeq2Seq:
    """Rebuild the real ``ASLSeq2Seq`` from the inference checkpoint contract."""
    config = checkpoint["config"]
    missing = [key for key in MODEL_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"checkpoint config is missing keys: {', '.join(missing)}")

    state = checkpoint["model_state"]
    embed = state.get("tgt_embed.weight")
    if embed is not None:
        vocab_size = int(embed.shape[0])
    else:
        vocab_size = max(int(i) for i in checkpoint["vocab"].values()) + 1

    pe = state.get("encoder.pe")
    encoder_max_len = int(pe.shape[1]) if pe is not None and pe.ndim == 3 else 8192

    model = ASLSeq2Seq(
        vocab_size=vocab_size,
        input_dim=int(config["input_features"]),
        hidden_dim=int(config["hidden_dim"]),
        enc_layers=int(config["enc_layers"]),
        dec_layers=int(config["dec_layers"]),
        num_heads=int(config["num_heads"]),
        dropout=dropout,
        max_len=encoder_max_len,
        temporal_downsample=int(config.get("temporal_downsample", 1)),
    )
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def apply_visual_ablation(
    src: torch.Tensor,
    src_lens: torch.Tensor,
    mode: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Perturb the encoder input for a grounding control.

    ``zero`` replaces the whole normalised trajectory with zeros (the training
    mean pose).  ``shuffle`` permutes the real frames of each sequence while
    leaving padding untouched, destroying temporal order but preserving frame
    statistics.
    """
    if mode in (None, "none"):
        return src
    if mode == "zero":
        return torch.zeros_like(src)
    if mode == "shuffle":
        out = src.clone()
        for i in range(src.size(0)):
            length = int(src_lens[i].item())
            if length <= 1:
                continue
            perm = torch.randperm(length, generator=generator).to(src.device)
            out[i, :length] = src[i, perm]
        return out
    raise ValueError(f"unknown visual ablation: {mode!r} (use none, zero, or shuffle)")


@torch.no_grad()
def decode_predictions(
    model: ASLSeq2Seq,
    loader: DataLoader,
    device,
    vocab_inv: dict[int, str],
    *,
    max_len: int = 48,
    ablate_visual: str = "none",
    ablation_seed: int = 42,
    n_examples: int = 0,
) -> tuple[list[str], list[str]]:
    """Greedy-decode a loader, optionally with a visual ablation."""
    model.eval()
    generator = torch.Generator()
    generator.manual_seed(int(ablation_seed))
    preds_all, refs_all = [], []

    for src, _tgt, src_lens, _tgt_lens, src_pad, texts in tqdm(
        loader, desc="  eval", leave=False, unit="batch"
    ):
        src = src.to(device)
        src_pad = src_pad.to(device)
        src = apply_visual_ablation(src, src_lens, ablate_visual, generator)
        out = model.greedy_decode(src, src_key_padding_mask=src_pad, max_len=max_len)

        for i in range(src.size(0)):
            tokens = []
            for tok in out[i].tolist():
                if tok == EOS:
                    break
                if tok not in (PAD, SOS, UNK):
                    tokens.append(vocab_inv.get(tok, ""))
            preds_all.append(" ".join(tokens))
            refs_all.append(texts[i])

    if n_examples:
        print("  Examples (pred -> ref):")
        for pred, ref in zip(preds_all[:n_examples], refs_all[:n_examples]):
            print(f"    PRED: {pred[:100]}")
            print(f"    REF:  {ref[:100]}")
            print()

    return preds_all, refs_all


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, scaler, device, amp, grad_accum):
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step, (src, tgt, src_lens, tgt_lens, src_pad, _) in enumerate(
        tqdm(loader, desc="  train", leave=False, unit="batch")
    ):
        src     = src.to(device, non_blocking=True)
        tgt     = tgt.to(device, non_blocking=True)
        src_pad = src_pad.to(device, non_blocking=True)

        dec_in  = tgt[:, :-1]
        dec_tgt = tgt[:, 1:]
        if dec_in.shape[1] == 0:
            continue

        with torch.amp.autocast("cuda", enabled=amp):
            logits = model(src, dec_in, src_key_padding_mask=src_pad)
            B, L, V = logits.shape
            loss = criterion(logits.reshape(-1, V), dec_tgt.reshape(-1))

        (scaler.scale(loss / grad_accum) if amp else (loss / grad_accum)).backward()

        if (step + 1) % grad_accum == 0 or (step + 1 == len(loader)):
            if amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def evaluate(
    model: ASLSeq2Seq,
    loader: DataLoader,
    device,
    vocab_inv: dict[int, str],
    *,
    max_len: int = 48,
    n_examples: int = 5,
    ablate_visual: str = "none",
    ablation_seed: int = 42,
) -> tuple[dict, list[str], list[str]]:
    """Decode a split and return (metrics, predictions, references)."""
    preds_all, refs_all = decode_predictions(
        model,
        loader,
        device,
        vocab_inv,
        max_len=max_len,
        ablate_visual=ablate_visual,
        ablation_seed=ablation_seed,
        n_examples=n_examples,
    )
    metrics = compute_metrics(preds_all, refs_all)
    print(
        f"  BLEU-4={metrics['bleu']:.2f}  BLEU-1={metrics['bleu_1']:.2f}  "
        f"WER={metrics['wer'] * 100:.2f}%",
        flush=True,
    )
    return metrics, preds_all, refs_all


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Train a compact pose -> English seq2seq baseline."
    )
    parser.add_argument("--data",       required=True)
    parser.add_argument("--save-dir",   default="checkpoints_seq2seq_baseline")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=3)
    parser.add_argument("--num-heads",  type=int, default=8)
    parser.add_argument("--max-vocab",  type=int, default=4000)
    parser.add_argument("--max-src",    type=int, default=600,
                        help="Max source frames (~40s at 15fps)")
    parser.add_argument("--max-tgt",    type=int, default=48)
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--dropout",    type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--temporal-downsample", type=int, choices=(1, 4), default=1,
                        help="Shrink encoder memory 4x with two stride-2 convolutions")
    parser.add_argument("--amp",        action="store_true")
    parser.add_argument("--resume",     action="store_true")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--pretrained-encoder", default="",
                        help="best_encoder_weights.pt or TemporalPoseEncoder checkpoint to initialize from")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze the pretrained encoder (requires --pretrained-encoder)")
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.max_tgt < 2:
        parser.error("--max-tgt must be at least 2 (it includes <sos> and <eos>)")
    if args.freeze_encoder and not args.pretrained_encoder:
        parser.error("--freeze-encoder requires --pretrained-encoder")
    ensure_metrics_available()

    encoder_path = (
        Path(args.pretrained_encoder).expanduser() if args.pretrained_encoder else None
    )
    encoder_init = {"pretrained": False, "sha256": None, "frozen": False}
    if encoder_path is not None:
        if not encoder_path.is_file():
            parser.error(f"pretrained encoder not found: {encoder_path}")
        encoder_init = {
            "pretrained": True,
            "sha256": _sha256_file(encoder_path),
            "frozen": bool(args.freeze_encoder),
        }

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # -----------------------------------------------------------------------
    # 1. Load stats and build vocabulary from training texts
    # -----------------------------------------------------------------------
    with h5py.File(args.data, "r") as f:
        mean = f["stats/mean"][:]
        std  = f["stats/std"][:]
        n_train = int(f["train/n"][()])
        train_texts = [f[f"train/texts/{i}"][()].decode("utf-8")
                       for i in range(n_train)]

    vocab = build_vocab(train_texts, max_vocab=args.max_vocab)
    vocab_inv = {v: k for k, v in vocab.items()}
    print(f"Vocabulary size: {len(vocab)}", flush=True)

    # -----------------------------------------------------------------------
    # 2. Datasets and loaders
    # -----------------------------------------------------------------------
    mk_ds = lambda split: SegmentDataset(
        args.data, split, vocab,
        max_src_frames=args.max_src, max_tgt_tokens=args.max_tgt,
        mean=mean, std=std,
    )
    train_ds = mk_ds("train")
    val_ds   = mk_ds("val")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"empty split: train={len(train_ds)} val={len(val_ds)}; "
            "need non-empty train and val groups in the H5"
        )

    with h5py.File(args.data, "r") as f:
        train_lens = [min(f[f"train/clips/{i}"].shape[0], args.max_src)
                      for i in range(len(train_ds))]
        val_lens   = [min(f[f"val/clips/{i}"].shape[0], args.max_src)
                      for i in range(len(val_ds))]

    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(train_lens, args.batch_size, shuffle=True),
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketBatchSampler(val_lens, args.batch_size, shuffle=False),
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # -----------------------------------------------------------------------
    # 3. Model
    # -----------------------------------------------------------------------
    model = ASLSeq2Seq(
        vocab_size=len(vocab), input_dim=POSE_DIM,
        hidden_dim=args.hidden_dim, enc_layers=args.enc_layers,
        dec_layers=args.dec_layers, num_heads=args.num_heads,
        dropout=args.dropout,
        temporal_downsample=args.temporal_downsample,
    ).to(device)
    if encoder_path is not None:
        load_pretrained_encoder(model, encoder_path)
        if args.freeze_encoder:
            for parameter in model.encoder.parameters():
                parameter.requires_grad = False
        print(
            f"Loaded pretrained encoder: {encoder_path} (frozen={args.freeze_encoder}, "
            f"sha256={encoder_init['sha256'][:12]})",
            flush=True,
        )
    print(
        f"Parameters: {sum(p.numel() for p in model.parameters()):,} "
        f"(trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    model_config = {
        "hidden_dim": args.hidden_dim,
        "enc_layers": args.enc_layers,
        "dec_layers": args.dec_layers,
        "num_heads": args.num_heads,
        "input_features": POSE_DIM,
        "max_tgt": args.max_tgt,
        "max_src": args.max_src,
        "temporal_downsample": args.temporal_downsample,
        "encoder_init": encoder_init,
    }
    data_meta = {
        "path": str(args.data),
        "train_segments": len(train_ds),
        "val_segments": len(val_ds),
    }
    history: list[dict] = []
    best_bleu: float | None = None
    best_wer: float | None = None
    best_epoch: int | None = None
    best_val: dict | None = None

    # -----------------------------------------------------------------------
    # 4. Resume
    # -----------------------------------------------------------------------
    start_epoch = 1
    ckpt_path = save_dir / "latest_checkpoint.pt"
    if args.resume and not ckpt_path.exists():
        parser.error(f"--resume was set but {ckpt_path} does not exist")
    if args.resume:
        ckpt = load_checkpoint(ckpt_path, device)
        saved_config = dict(ckpt.get("config", {}))
        saved_config.setdefault("temporal_downsample", 1)
        if saved_config != model_config:
            raise SystemExit(
                "resume checkpoint config does not match current arguments; "
                "start a new run or restore the original configuration"
            )
        saved_data = ckpt.get("data") or {}
        for key in ("train_segments", "val_segments"):
            if key in saved_data and int(saved_data[key]) != data_meta[key]:
                raise SystemExit(
                    f"resume checkpoint data count mismatch for {key}: "
                    f"{saved_data[key]} != {data_meta[key]}"
                )
        if "vocab" in ckpt and ckpt["vocab"] != vocab:
            raise SystemExit("resume checkpoint vocabulary does not match current training texts")
        if "normalization" in ckpt:
            saved_norm = ckpt["normalization"]
            if not (
                np.allclose(saved_norm["mean"], mean) and np.allclose(saved_norm["std"], std)
            ):
                raise SystemExit("resume checkpoint normalization does not match current H5")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_bleu = ckpt.get("best_bleu")
        best_wer = ckpt.get("best_wer")
        best_epoch = ckpt.get("best_epoch")
        best_val = ckpt.get("best_val")
        history = list(ckpt.get("history", []))
        rng_state = ckpt.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            np_state = rng_state["numpy"]
            np.random.set_state((
                np_state[0], np.asarray(np_state[1], dtype=np.uint32),
                int(np_state[2]), int(np_state[3]), float(np_state[4]),
            ))
            torch.set_rng_state(rng_state["torch"])
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        if "scaler_state" in ckpt and ckpt["scaler_state"] is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        print(
            f"Resumed from epoch {start_epoch - 1}; best BLEU-4={best_bleu}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 5. Training loop
    # -----------------------------------------------------------------------
    print("=" * 60, flush=True)
    print(f"Seq2seq baseline  |  {len(train_ds)} train / {len(val_ds)} val segments", flush=True)
    print(f"  hidden={args.hidden_dim}  enc={args.enc_layers}  dec={args.dec_layers}", flush=True)
    print("=" * 60, flush=True)

    best_path = save_dir / "best_checkpoint.pt"
    metrics_path = save_dir / "metrics.json"

    def metrics_snapshot() -> dict:
        return {
            "source": "train_seq2seq_baseline",
            "target_contract": "sos_body_eos",
            "config": vars(args),
            "data": data_meta,
            "epochs": history,
            "best": {
                "epoch": best_epoch,
                "bleu": best_bleu,
                "wer": best_wer,
                "val": best_val,
                "checkpoint": str(best_path) if best_epoch is not None else None,
            },
        }

    last_entropy = None
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.monotonic()
        loss = train_epoch(model, train_loader, optimizer, scaler,
                           device, args.amp, args.grad_accum)
        val_metrics, _, _ = evaluate(
            model, val_loader, device, vocab_inv, max_len=args.max_tgt,
        )

        # Kept as a diagnostic only; validation BLEU-4/WER drive checkpoint choice.
        entropy = measure_cross_attn_entropy(model, val_loader, device, n_batches=30)
        last_entropy = entropy

        scheduler.step()
        elapsed = time.monotonic() - t0

        val_bleu = float(val_metrics["bleu"])
        val_wer = float(val_metrics["wer"])
        is_best = (
            best_bleu is None
            or val_bleu > best_bleu
            or (val_bleu == best_bleu and (best_wer is None or val_wer < best_wer))
        )
        if is_best:
            best_bleu = val_bleu
            best_wer = val_wer
            best_epoch = epoch
            best_val = val_metrics

        history.append({
            "epoch": epoch,
            "train_loss": float(loss),
            "val": val_metrics,
            "xattn_entropy": float(entropy),
            "elapsed_s": float(elapsed),
        })

        numpy_rng = np.random.get_state()
        payload = {
            "model_state": model.state_dict(),
            "vocab": vocab,
            "config": model_config,
            "source": "train_seq2seq_baseline",
            "epoch": epoch,
            "data": data_meta,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_bleu": best_bleu,
            "best_wer": best_wer,
            "best_epoch": best_epoch,
            "best_val": best_val,
            "val": val_metrics,
            "history": history,
            "normalization": {
                "mean": mean.tolist(),
                "std": std.tolist(),
            },
            "rng_state": {
                "python": random.getstate(),
                "numpy": [
                    numpy_rng[0], numpy_rng[1].tolist(),
                    int(numpy_rng[2]), int(numpy_rng[3]), float(numpy_rng[4]),
                ],
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            "scaler_state": scaler.state_dict(),
        }
        torch.save(payload, ckpt_path)
        if is_best:
            torch.save(payload, best_path)

        metrics_path.write_text(
            json.dumps(metrics_snapshot(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        marker = " *" if is_best else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"loss={loss:.4f}  BLEU-4={val_bleu:.2f}  "
            f"WER={val_wer * 100:.2f}%  xattn_entropy={entropy:.4f}  "
            f"{elapsed:.0f}s{marker}",
            flush=True,
        )

    if last_entropy is not None:
        print(f"\nFinal cross-attention entropy: {last_entropy:.4f}", flush=True)
    if best_bleu is not None:
        print(
            f"Best validation BLEU-4: {best_bleu:.2f}  "
            f"WER: {best_wer * 100:.2f}%  (epoch {best_epoch})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    main()
