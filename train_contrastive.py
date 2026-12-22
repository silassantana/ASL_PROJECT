#!/usr/bin/env python3
"""Sign-to-text contrastive alignment (InfoNCE) + honest retrieval probe.

Trains ``TemporalPoseEncoder`` with an attention-pooling head to align ASL
landmark sequences with English sentence embeddings using symmetric
multi-positive InfoNCE (CLIP-style) loss, optionally combined with masked-pose
reconstruction.

Why this exists: plain teacher-forced seq2seq CE lets the decoder ignore the
visual encoder and win on English n-gram priors.  Contrastive alignment
**directly forces** the pose encoder to separate different signed sentences,
and held-out retrieval (R@1 / R@5 / R@10 / MRR vs chance, under ``real``,
``zero``, and ``shuffle`` inputs) immediately proves whether the encoder
carries real visual semantics.

Text embedding backends:
  * Default: any HuggingFace encoder (e.g. ``sentence-transformers/all-MiniLM-L6-v2``),
    frozen and precomputed once per split for fast T4 training.
  * ``hashed-bow``: dependency-free deterministic hashed bag-of-words vectors
    for CPU unit tests and offline checks.

Saved artifacts in ``--save-dir``:
  * ``best_encoder_weights.pt`` — pure ``TemporalPoseEncoder`` weights (no
    ``mask_head``), directly loadable by ``train_seq2seq.py --pretrained-encoder``.
  * ``best_checkpoint.pt`` — encoder + attention pool + projections + stats.
  * ``metrics.json`` — per-epoch history and best val/test retrieval metrics
    including ``real`` / ``zero`` / ``shuffle`` controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asl_metrics import normalize_text  # noqa: E402
from pose_features import canonicalize_poses  # noqa: E402
from train_temporal_encoder import (  # noqa: E402
    BucketBatchSampler,
    TemporalPoseEncoder,
    compute_segment_stats,
    make_span_mask,
)


# ---------------------------------------------------------------------------
# Text embedding backends
# ---------------------------------------------------------------------------

def encode_texts_hashed_bow(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic, download-free bag-of-words embeddings for offline tests."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        tokens = normalize_text(text).split()
        if not tokens:
            continue
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            out[i, idx] += sign
        norm = float(np.linalg.norm(out[i]))
        if norm > 0:
            out[i] /= norm
    return out


def encode_texts_hf(
    texts: list[str],
    model_name: str,
    device: torch.device,
    batch_size: int = 128,
    max_length: int = 64,
) -> np.ndarray:
    """Encode sentences with a frozen HuggingFace transformer (mean-pooled, L2-normed)."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            hidden = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled.float(), dim=-1)
            chunks.append(pooled.cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(chunks, axis=0).astype(np.float32)


def compute_text_embeddings(
    texts: list[str],
    backend: str,
    device: torch.device,
    dim: int = 384,
) -> np.ndarray:
    if backend == "hashed-bow":
        return encode_texts_hashed_bow(texts, dim=dim)
    return encode_texts_hf(texts, model_name=backend, device=device)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ContrastiveSegmentDataset(Dataset):
    """Segment H5 clips paired with precomputed sentence embeddings."""

    def __init__(
        self,
        h5_path: str,
        split: str,
        text_embs: np.ndarray,
        texts: list[str],
        *,
        max_src: int = 600,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        canonical_features: bool = False,
        augment: bool = False,
        frame_dropout: float = 0.0,
        noise_std: float = 0.0,
    ):
        self.h5_path = h5_path
        self.split = split
        self.text_embs = text_embs
        self.texts = texts
        self.norm_texts = [normalize_text(t) for t in texts]
        self.max_src = max_src
        self.mean = mean
        self.std = std
        self.canonical_features = canonical_features
        self.augment = augment
        self.frame_dropout = frame_dropout
        self.noise_std = noise_std
        self._h5 = None

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        self._open()
        clip = self._h5[f"{self.split}/clips/{idx}"][: self.max_src].astype(np.float32)
        if self.canonical_features:
            clip = canonicalize_poses(clip)
        if self.mean is not None and self.std is not None:
            clip = np.clip((clip - self.mean) / self.std, -10.0, 10.0).astype(np.float32)
        if self.augment:
            if self.noise_std > 0:
                clip = clip + np.random.normal(0.0, self.noise_std, clip.shape).astype(np.float32)
            if self.frame_dropout > 0 and len(clip) > 4:
                keep = np.random.rand(len(clip)) >= self.frame_dropout
                if keep.sum() >= 2:
                    clip = clip[keep]
        return (
            torch.from_numpy(clip),
            torch.from_numpy(self.text_embs[idx]),
            self.norm_texts[idx],
            idx,
        )


def collate_contrastive(batch):
    clips, text_embs, norm_texts, indices = zip(*batch)
    lengths = [c.shape[0] for c in clips]
    T_max = max(lengths)
    D = clips[0].shape[1]
    B = len(clips)

    src = torch.zeros(B, T_max, D)
    src_pad = torch.ones(B, T_max, dtype=torch.bool)
    for i, (c, sl) in enumerate(zip(clips, lengths)):
        src[i, :sl] = c
        src_pad[i, :sl] = False

    txt = torch.stack(text_embs, dim=0)
    return src, src_pad, torch.tensor(lengths), txt, list(norm_texts), list(indices)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AttentionPool(nn.Module):
    """Single-query masked attention pooling over ``[B, T, D]`` encoder states."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.proj(x).squeeze(-1)  # [B, T]
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask.bool(), -1e4)
        weights = torch.softmax(scores, dim=1)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class SignTextContrastive(nn.Module):
    """Dual-encoder aligning ``TemporalPoseEncoder`` with frozen text embeddings."""

    def __init__(
        self,
        input_dim: int,
        text_dim: int,
        *,
        hidden_dim: int = 256,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        conv_kernel: int = 8,
        dropout: float = 0.1,
        temporal_downsample: int = 1,
    ):
        super().__init__()
        self.encoder = TemporalPoseEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            conv_kernel=conv_kernel,
            temporal_downsample=temporal_downsample,
        )
        self.pool = AttentionPool(hidden_dim)
        self.sign_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, embed_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_sign(self, src: torch.Tensor, src_pad: torch.Tensor | None = None) -> torch.Tensor:
        memory = self.encoder.encode(src, src_key_padding_mask=src_pad)
        mem_mask = self.encoder.output_padding_mask(src_pad)
        pooled = self.pool(memory, mem_mask)
        return F.normalize(self.sign_proj(pooled), dim=-1)

    def encode_text(self, txt: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_proj(txt), dim=-1)

    def scaled_similarity(self, sign_z: torch.Tensor, text_z: torch.Tensor) -> torch.Tensor:
        scale = self.logit_scale.exp().clamp(min=1.0, max=100.0)
        return scale * (sign_z @ text_z.T)

    def forward(
        self,
        src: torch.Tensor,
        src_pad: torch.Tensor,
        txt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_sign(src, src_pad), self.encode_text(txt)


def multi_positive_infonce(logits: torch.Tensor, norm_texts: list[str]) -> torch.Tensor:
    """Symmetric InfoNCE that treats identical normalized texts as shared positives."""
    B = logits.size(0)
    pos = torch.eye(B, device=logits.device, dtype=torch.bool)
    for i in range(B):
        ti = norm_texts[i]
        if not ti:
            continue
        for j in range(i + 1, B):
            if norm_texts[j] == ti:
                pos[i, j] = True
                pos[j, i] = True
    targets = pos.float()
    targets_s2t = targets / targets.sum(dim=1, keepdim=True).clamp(min=1.0)
    targets_t2s = targets / targets.sum(dim=0, keepdim=True).clamp(min=1.0)
    loss_s2t = -(targets_s2t * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    loss_t2s = -(targets_t2s * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
    return 0.5 * (loss_s2t + loss_t2s)


# ---------------------------------------------------------------------------
# Retrieval evaluation & visual ablations
# ---------------------------------------------------------------------------

def _ablate(src: torch.Tensor, lengths: torch.Tensor, mode: str, gen: torch.Generator) -> torch.Tensor:
    if mode == "none":
        return src
    if mode == "zero":
        return torch.zeros_like(src)
    if mode == "shuffle":
        out = src.clone()
        for i in range(src.size(0)):
            length = int(lengths[i].item())
            if length > 1:
                perm = torch.randperm(length, generator=gen).to(src.device)
                out[i, :length] = src[i, perm]
        return out
    raise ValueError(f"unknown visual ablation: {mode!r}")


def _retrieval_metrics(sim: np.ndarray, direction: str) -> dict[str, float]:
    """Compute R@1, R@5, R@10, MedR, MeanR, MRR for square cosine matrix ``sim``."""
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    p = direction
    return {
        f"{p}_r1": float((ranks <= 1).mean()),
        f"{p}_r5": float((ranks <= 5).mean()),
        f"{p}_r10": float((ranks <= 10).mean()),
        f"{p}_medr": float(np.median(ranks)),
        f"{p}_meanr": float(ranks.mean()),
        f"{p}_mrr": float((1.0 / ranks).mean()),
    }


@torch.no_grad()
def evaluate_retrieval(
    model: SignTextContrastive,
    loader: DataLoader,
    device: torch.device,
    *,
    ablate_visual: str = "none",
    ablation_seed: int = 42,
) -> dict[str, float]:
    """Run full-split Sign↔Text retrieval under ``none`` / ``zero`` / ``shuffle``."""
    model.eval()
    gen = torch.Generator().manual_seed(int(ablation_seed))
    sign_zs, text_zs, order_idx = [], [], []
    for src, src_pad, lengths, txt, _, idxs in loader:
        src = _ablate(src.to(device), lengths, ablate_visual, gen)
        src_pad = src_pad.to(device)
        txt = txt.to(device)
        sign_zs.append(model.encode_sign(src, src_pad).cpu().numpy())
        text_zs.append(model.encode_text(txt).cpu().numpy())
        order_idx.extend(idxs)

    sign_mat = np.concatenate(sign_zs, axis=0)
    text_mat = np.concatenate(text_zs, axis=0)
    sim = sign_mat @ text_mat.T
    n = sim.shape[0]
    diag = np.diag(sim)
    off_mask = ~np.eye(n, dtype=bool)
    off_mean = float(sim[off_mask].mean()) if n > 1 else 0.0

    metrics = {
        "num_examples": int(n),
        "chance_r1": float(1.0 / max(n, 1)),
        "chance_r5": float(min(5.0 / max(n, 1), 1.0)),
        "chance_r10": float(min(10.0 / max(n, 1), 1.0)),
        "diag_sim": float(diag.mean()),
        "offdiag_sim": off_mean,
        "diag_gap": float(diag.mean() - off_mean),
        "ablate_visual": ablate_visual,
    }
    metrics.update(_retrieval_metrics(sim, "s2t"))
    metrics.update(_retrieval_metrics(sim.T, "t2s"))
    metrics["mean_mrr"] = 0.5 * (metrics["s2t_mrr"] + metrics["t2s_mrr"])
    return metrics


def save_encoder_weights(path: Path, model: SignTextContrastive) -> None:
    """Save pure ``TemporalPoseEncoder`` weights (no ``mask_head``) for seq2seq init."""
    state = {
        k: v for k, v in model.encoder.state_dict().items()
        if not k.startswith("mask_head.")
    }
    torch.save(state, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="Segment H5 path")
    parser.add_argument("--save-dir", default="runs/contrastive_v1")
    parser.add_argument("--text-encoder", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="HuggingFace text model name or 'hashed-bow'")
    parser.add_argument("--canonical-features", action="store_true",
                        help="Convert raw landmarks to shoulder-centered canonical features")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--conv-kernel", type=int, default=8)
    parser.add_argument("--temporal-downsample", type=int, choices=(1, 4), default=1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--max-src", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--masked-pose-weight", type=float, default=0.0,
                        help="Optional auxiliary masked-pose MSE weight (requires downsample=1)")
    parser.add_argument("--mask-ratio", type=float, default=0.20)
    parser.add_argument("--frame-dropout", type=float, default=0.10)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-test", action="store_true",
                        help="Evaluate real/zero/shuffle on the test split after training")
    parser.add_argument("--pretrained-encoder", default="",
                        help="Optional TemporalPoseEncoder weights to initialize from")
    args = parser.parse_args(argv)

    if args.masked_pose_weight > 0 and args.temporal_downsample != 1:
        parser.error("--masked-pose-weight requires --temporal-downsample 1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Read texts and splits
    splits_to_load = ["train", "val"]
    with h5py.File(args.data, "r") as f:
        if args.eval_test and "test" in f and "n" in f["test"]:
            splits_to_load.append("test")
        texts_by_split: dict[str, list[str]] = {}
        lens_by_split: dict[str, list[int]] = {}
        for split in splits_to_load:
            n = int(f[f"{split}/n"][()])
            texts_by_split[split] = [f[f"{split}/texts/{i}"][()].decode("utf-8") for i in range(n)]
            lens_by_split[split] = [
                min(int(f[f"{split}/clips/{i}"].shape[0]), args.max_src) for i in range(n)
            ]
        h5_mean = np.asarray(f["stats/mean"][:], dtype=np.float32) if "stats/mean" in f else None
        h5_std = np.asarray(f["stats/std"][:], dtype=np.float32) if "stats/std" in f else None

    # Normalization stats
    if args.canonical_features:
        print("Computing canonical feature stats on train split ...", flush=True)
        mean, std = compute_segment_stats(
            args.data, len(texts_by_split["train"]), args.max_src, canonical_features=True,
        )
    elif h5_mean is not None and h5_std is not None:
        mean, std = h5_mean, h5_std
    else:
        mean, std = compute_segment_stats(
            args.data, len(texts_by_split["train"]), args.max_src, canonical_features=False,
        )
    input_dim = int(mean.shape[0])

    # Precompute frozen text embeddings
    print(f"Encoding text with {args.text_encoder} ...", flush=True)
    text_embs: dict[str, np.ndarray] = {}
    for split in splits_to_load:
        text_embs[split] = compute_text_embeddings(
            texts_by_split[split], args.text_encoder, device,
        )
    text_dim = int(text_embs["train"].shape[1])
    print(f"Input pose dim={input_dim}, text dim={text_dim}", flush=True)

    train_ds = ContrastiveSegmentDataset(
        args.data, "train", text_embs["train"], texts_by_split["train"],
        max_src=args.max_src, mean=mean, std=std,
        canonical_features=args.canonical_features,
        augment=True, frame_dropout=args.frame_dropout, noise_std=args.noise_std,
    )
    val_ds = ContrastiveSegmentDataset(
        args.data, "val", text_embs["val"], texts_by_split["val"],
        max_src=args.max_src, mean=mean, std=std,
        canonical_features=args.canonical_features,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(lens_by_split["train"], args.batch_size, shuffle=True),
        collate_fn=collate_contrastive,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_contrastive, num_workers=args.num_workers,
    )

    model = SignTextContrastive(
        input_dim=input_dim,
        text_dim=text_dim,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        conv_kernel=args.conv_kernel,
        dropout=args.dropout,
        temporal_downsample=args.temporal_downsample,
    ).to(device)

    if args.pretrained_encoder:
        state = torch.load(args.pretrained_encoder, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        state = {k: v for k, v in state.items() if not k.startswith("mask_head.")}
        missing, unexpected = model.encoder.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"unexpected keys in pretrained encoder: {unexpected}")
        non_mask_missing = [k for k in missing if not k.startswith("mask_head.")]
        if non_mask_missing:
            raise ValueError(f"missing encoder keys: {non_mask_missing}")
        print(f"Loaded pretrained encoder from {args.pretrained_encoder}", flush=True)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )

    def lr_lambda(epoch: int) -> float:
        if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    best_score = -1.0
    best_epoch = 0
    best_val: dict[str, float] | None = None
    history: list[dict] = []

    best_ckpt_path = save_dir / "best_checkpoint.pt"
    best_enc_path = save_dir / "best_encoder_weights.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        total_loss = 0.0
        total_con = 0.0
        total_mpm = 0.0
        n_steps = 0

        for src, src_pad, lengths, txt, norm_texts, _ in tqdm(
            train_loader, desc=f"  ep{epoch}", leave=False, unit="batch"
        ):
            src = src.to(device, non_blocking=True)
            src_pad = src_pad.to(device, non_blocking=True)
            txt = txt.to(device, non_blocking=True)
            if src.size(0) < 2:
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                sign_z, text_z = model(src, src_pad, txt)
                logits = model.scaled_similarity(sign_z, text_z)
                con_loss = multi_positive_infonce(logits, norm_texts)
                loss = con_loss
                mpm_val = 0.0
                if args.masked_pose_weight > 0:
                    fmask = make_span_mask(lengths, mask_ratio=args.mask_ratio).to(device)
                    active = fmask & ~src_pad
                    if active.any():
                        pred = model.encoder(src, active, src_key_padding_mask=src_pad)
                        mpm_loss = ((pred[active] - src[active]) ** 2).mean()
                        loss = loss + args.masked_pose_weight * mpm_loss
                        mpm_val = float(mpm_loss.item())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            total_con += float(con_loss.item())
            total_mpm += mpm_val
            n_steps += 1

        scheduler.step()
        val_metrics = evaluate_retrieval(model, val_loader, device, ablate_visual="none")
        score = float(val_metrics["mean_mrr"])
        elapsed = time.monotonic() - t0
        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            best_val = val_metrics
            save_encoder_weights(best_enc_path, model)
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val": val_metrics,
                "config": {
                    "input_dim": input_dim,
                    "text_dim": text_dim,
                    "hidden_dim": args.hidden_dim,
                    "embed_dim": args.embed_dim,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "conv_kernel": args.conv_kernel,
                    "temporal_downsample": args.temporal_downsample,
                    "canonical_features": bool(args.canonical_features),
                    "text_encoder": args.text_encoder,
                    "max_src": args.max_src,
                },
                "normalization": {"mean": mean.tolist(), "std": std.tolist()},
            }, best_ckpt_path)

        row = {
            "epoch": epoch,
            "loss": total_loss / max(n_steps, 1),
            "con_loss": total_con / max(n_steps, 1),
            "mpm_loss": total_mpm / max(n_steps, 1),
            "logit_scale": float(model.logit_scale.exp().clamp(1.0, 100.0).item()),
            "val": val_metrics,
            "elapsed_s": elapsed,
        }
        history.append(row)
        mark = " *" if is_best else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs}  loss={row['loss']:.4f}  "
            f"val_s2t R@1={val_metrics['s2t_r1']*100:.1f}% "
            f"R@5={val_metrics['s2t_r5']*100:.1f}% "
            f"R@10={val_metrics['s2t_r10']*100:.1f}% "
            f"MedR={val_metrics['s2t_medr']:.0f} "
            f"gap={val_metrics['diag_gap']:.3f}  "
            f"{elapsed:.0f}s{mark}",
            flush=True,
        )

    test_results: dict[str, dict[str, float]] = {}
    if "test" in splits_to_load and best_ckpt_path.is_file():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        test_ds = ContrastiveSegmentDataset(
            args.data, "test", text_embs["test"], texts_by_split["test"],
            max_src=args.max_src, mean=mean, std=std,
            canonical_features=args.canonical_features,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_contrastive, num_workers=args.num_workers,
        )
        for mode in ("none", "zero", "shuffle"):
            m = evaluate_retrieval(model, test_loader, device, ablate_visual=mode)
            test_results[mode] = m
            print(
                f"TEST [{mode:7s}] n={m['num_examples']}  "
                f"s2t R@1={m['s2t_r1']*100:.1f}% R@5={m['s2t_r5']*100:.1f}% "
                f"R@10={m['s2t_r10']*100:.1f}% MedR={m['s2t_medr']:.0f} "
                f"MRR={m['s2t_mrr']:.4f}  gap={m['diag_gap']:.3f}  "
                f"(chance R@1={m['chance_r1']*100:.1f}% R@10={m['chance_r10']*100:.1f}%)",
                flush=True,
            )

    summary = {
        "source": "train_contrastive",
        "config": vars(args),
        "input_dim": input_dim,
        "text_dim": text_dim,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "test": test_results,
        "history": history,
    }
    (save_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(f"Saved best encoder weights to {best_enc_path} (epoch {best_epoch})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
