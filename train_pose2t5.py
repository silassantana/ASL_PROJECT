#!/usr/bin/env python3
"""Pose trajectory -> pretrained T5/Flan-T5 seq2seq trainer with grounding checks.

Connects ``TemporalPoseEncoder`` (optionally initialized from masked-pose or
contrastive Sign<->Text pretraining) to a pretrained HuggingFace T5 decoder
(default: ``google/flan-t5-small``) via a lightweight linear/MLP projection
and optional 4x temporal downsampling.

Why this exists alongside ``train_seq2seq.py``:
  * Eliminates the ~12% OOV / ``<unk>`` rate of the 4,000-word baseline vocab.
  * Starts from a decoder that already knows English syntax and vocabulary so
    small datasets (like the 270-video How2Sign subset) spend capacity on the
    visual-to-semantic bridge rather than learning English bigrams from scratch.
  * Optionally applies a **freeze-encoder warmup** and/or an **auxiliary
    InfoNCE alignment loss** against a frozen text projection so the decoder
    cannot ignore the visual stream.
  * Automatically evaluates ``--ablate-visual none``, ``zero``, and ``shuffle``
    on the held-out test split, plus unique-prediction count.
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

from asl_metrics import compute_metrics, ensure_metrics_available, normalize_text  # noqa: E402
from pose_features import canonicalize_poses  # noqa: E402
from train_contrastive import (  # noqa: E402
    AttentionPool,
    compute_text_embeddings,
    multi_positive_infonce,
)
from train_temporal_encoder import (  # noqa: E402
    BucketBatchSampler,
    TemporalPoseEncoder,
    compute_segment_stats,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Pose2T5Dataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        split: str,
        tokenizer,
        *,
        max_src: int = 600,
        max_tgt: int = 64,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        canonical_features: bool = False,
        text_embs: np.ndarray | None = None,
        augment: bool = False,
        frame_dropout: float = 0.0,
        noise_std: float = 0.0,
    ):
        self.h5_path = h5_path
        self.split = split
        self.tokenizer = tokenizer
        self.max_src = max_src
        self.max_tgt = max_tgt
        self.mean = mean
        self.std = std
        self.canonical_features = canonical_features
        self.text_embs = text_embs
        self.augment = augment
        self.frame_dropout = frame_dropout
        self.noise_std = noise_std
        self._h5 = None
        with h5py.File(h5_path, "r") as f:
            self.n = int(f[f"{split}/n"][()])

    def _open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r", swmr=True)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        self._open()
        clip = self._h5[f"{self.split}/clips/{idx}"][: self.max_src].astype(np.float32)
        text = self._h5[f"{self.split}/texts/{idx}"][()].decode("utf-8")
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
        tok = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_tgt,
            add_special_tokens=True,
            return_tensors=None,
        )["input_ids"]
        emb = torch.from_numpy(self.text_embs[idx]) if self.text_embs is not None else None
        return torch.from_numpy(clip), torch.tensor(tok, dtype=torch.long), text, emb


def collate_pose2t5(batch):
    clips, label_seqs, texts, embs = zip(*batch)
    src_lens = [c.shape[0] for c in clips]
    T_max = max(src_lens)
    D = clips[0].shape[1]
    B = len(clips)

    src = torch.zeros(B, T_max, D)
    src_pad = torch.ones(B, T_max, dtype=torch.bool)
    for i, (c, sl) in enumerate(zip(clips, src_lens)):
        src[i, :sl] = c
        src_pad[i, :sl] = False

    L_max = max(len(t) for t in label_seqs)
    labels = torch.full((B, L_max), -100, dtype=torch.long)
    for i, t in enumerate(label_seqs):
        labels[i, : len(t)] = t

    emb_batch = torch.stack(embs, dim=0) if embs[0] is not None else None
    norm_texts = [normalize_text(t) for t in texts]
    return src, src_pad, torch.tensor(src_lens), labels, list(texts), norm_texts, emb_batch


class Pose2T5(nn.Module):
    """TemporalPoseEncoder -> projection adapter -> pretrained T5 decoder."""

    def __init__(
        self,
        input_dim: int,
        t5_model_name: str = "google/flan-t5-small",
        *,
        hidden_dim: int = 256,
        enc_layers: int = 4,
        num_heads: int = 8,
        conv_kernel: int = 8,
        dropout: float = 0.1,
        temporal_downsample: int = 1,
        aux_text_dim: int = 0,
        aux_embed_dim: int = 256,
    ):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM
        from transformers.modeling_outputs import BaseModelOutput

        self._BaseModelOutput = BaseModelOutput
        self.encoder = TemporalPoseEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=enc_layers,
            num_heads=num_heads,
            dropout=dropout,
            conv_kernel=conv_kernel,
            temporal_downsample=temporal_downsample,
        )
        del self.encoder.mask_head

        self.t5 = AutoModelForSeq2SeqLM.from_pretrained(t5_model_name)
        d_model = int(self.t5.config.d_model)
        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.aux_text_dim = int(aux_text_dim)
        if aux_text_dim > 0:
            self.pool = AttentionPool(hidden_dim)
            self.sign_proj = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, aux_embed_dim),
            )
            self.text_proj = nn.Sequential(
                nn.LayerNorm(aux_text_dim),
                nn.Linear(aux_text_dim, aux_embed_dim),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_memory(self, src: torch.Tensor, src_pad: torch.Tensor):
        memory = self.encoder.encode(src, src_key_padding_mask=src_pad)
        mem_pad = self.encoder.output_padding_mask(src_pad)
        enc_hidden = self.adapter(memory)
        attn_mask = (~mem_pad).long() if mem_pad is not None else torch.ones(
            enc_hidden.shape[:2], dtype=torch.long, device=enc_hidden.device
        )
        return memory, mem_pad, enc_hidden, attn_mask

    def forward(self, src: torch.Tensor, src_pad: torch.Tensor, labels: torch.Tensor):
        memory, mem_pad, enc_hidden, attn_mask = self.encode_memory(src, src_pad)
        outputs = self.t5(
            encoder_outputs=self._BaseModelOutput(last_hidden_state=enc_hidden),
            attention_mask=attn_mask,
            labels=labels,
        )
        return outputs.loss, memory, mem_pad

    def aux_contrastive_loss(
        self,
        memory: torch.Tensor,
        mem_pad: torch.Tensor,
        text_embs: torch.Tensor,
        norm_texts: list[str],
    ) -> torch.Tensor:
        pooled = self.pool(memory, mem_pad)
        sign_z = F.normalize(self.sign_proj(pooled), dim=-1)
        text_z = F.normalize(self.text_proj(text_embs), dim=-1)
        scale = self.logit_scale.exp().clamp(min=1.0, max=100.0)
        return multi_positive_infonce(scale * (sign_z @ text_z.T), norm_texts)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        src_pad: torch.Tensor,
        *,
        max_new_tokens: int = 48,
        num_beams: int = 1,
    ) -> torch.Tensor:
        _, _, enc_hidden, attn_mask = self.encode_memory(src, src_pad)
        return self.t5.generate(
            encoder_outputs=self._BaseModelOutput(last_hidden_state=enc_hidden),
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )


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


@torch.no_grad()
def evaluate_split(
    model: Pose2T5,
    loader: DataLoader,
    tokenizer,
    device: torch.device,
    *,
    max_new_tokens: int = 48,
    num_beams: int = 1,
    ablate_visual: str = "none",
    ablation_seed: int = 42,
) -> tuple[dict, list[str], list[str]]:
    model.eval()
    gen = torch.Generator().manual_seed(int(ablation_seed))
    preds, refs = [], []
    for src, src_pad, lengths, _, texts, _, _ in tqdm(loader, desc=f"  eval({ablate_visual})", leave=False):
        src = _ablate(src.to(device), lengths, ablate_visual, gen)
        src_pad = src_pad.to(device)
        out_ids = model.generate(src, src_pad, max_new_tokens=max_new_tokens, num_beams=num_beams)
        decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        preds.extend(decoded)
        refs.extend(texts)
    metrics = compute_metrics(preds, refs)
    metrics["unique_preds"] = len(set(normalize_text(p) for p in preds))
    metrics["ablate_visual"] = ablate_visual
    return metrics, preds, refs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True)
    parser.add_argument("--save-dir", default="runs/pose2t5_v1")
    parser.add_argument("--t5-model", default="google/flan-t5-small")
    parser.add_argument("--canonical-features", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--conv-kernel", type=int, default=8)
    parser.add_argument("--temporal-downsample", type=int, choices=(1, 4), default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-src", type=int, default=600)
    parser.add_argument("--max-tgt", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--enc-lr", type=float, default=2e-4)
    parser.add_argument("--dec-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--freeze-t5-epochs", type=int, default=0,
                        help="Train only encoder+adapter for the first N epochs")
    parser.add_argument("--pretrained-encoder", default="")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--aux-con-weight", type=float, default=0.0,
                        help="Optional auxiliary InfoNCE alignment weight")
    parser.add_argument("--text-encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--frame-dropout", type=float, default=0.05)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args(argv)

    ensure_metrics_available()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    from transformers import AutoTokenizer

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.t5_model)

    with h5py.File(args.data, "r") as f:
        n_train = int(f["train/n"][()])
        n_val = int(f["val/n"][()])
        train_lens = [min(int(f[f"train/clips/{i}"].shape[0]), args.max_src) for i in range(n_train)]
        val_lens = [min(int(f[f"val/clips/{i}"].shape[0]), args.max_src) for i in range(n_val)]
        train_texts = [f[f"train/texts/{i}"][()].decode("utf-8") for i in range(n_train)]
        h5_mean = np.asarray(f["stats/mean"][:], dtype=np.float32) if "stats/mean" in f else None
        h5_std = np.asarray(f["stats/std"][:], dtype=np.float32) if "stats/std" in f else None
        has_test = "test" in f and "n" in f["test"]

    if args.canonical_features:
        print("Computing canonical feature stats on train split ...", flush=True)
        mean, std = compute_segment_stats(
            args.data, n_train, args.max_src, canonical_features=True,
        )
    elif h5_mean is not None and h5_std is not None:
        mean, std = h5_mean, h5_std
    else:
        mean, std = compute_segment_stats(
            args.data, n_train, args.max_src, canonical_features=False,
        )
    input_dim = int(mean.shape[0])

    train_text_embs = None
    aux_text_dim = 0
    if args.aux_con_weight > 0:
        print(f"Precomputing text embeddings for aux InfoNCE ({args.text_encoder}) ...", flush=True)
        train_text_embs = compute_text_embeddings(train_texts, args.text_encoder, device)
        aux_text_dim = int(train_text_embs.shape[1])

    train_ds = Pose2T5Dataset(
        args.data, "train", tokenizer,
        max_src=args.max_src, max_tgt=args.max_tgt, mean=mean, std=std,
        canonical_features=args.canonical_features, text_embs=train_text_embs,
        augment=True, frame_dropout=args.frame_dropout, noise_std=args.noise_std,
    )
    val_ds = Pose2T5Dataset(
        args.data, "val", tokenizer,
        max_src=args.max_src, max_tgt=args.max_tgt, mean=mean, std=std,
        canonical_features=args.canonical_features,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(train_lens, args.batch_size, shuffle=True),
        collate_fn=collate_pose2t5,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=BucketBatchSampler(val_lens, args.batch_size, shuffle=False),
        collate_fn=collate_pose2t5,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = Pose2T5(
        input_dim=input_dim,
        t5_model_name=args.t5_model,
        hidden_dim=args.hidden_dim,
        enc_layers=args.enc_layers,
        num_heads=args.num_heads,
        conv_kernel=args.conv_kernel,
        dropout=args.dropout,
        temporal_downsample=args.temporal_downsample,
        aux_text_dim=aux_text_dim,
    ).to(device)

    enc_sha = None
    if args.pretrained_encoder:
        p = Path(args.pretrained_encoder)
        enc_sha = _sha256_file(p)
        state = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        state = {k: v for k, v in state.items() if not k.startswith("mask_head.")}
        model.encoder.load_state_dict(state, strict=True)
        print(f"Loaded pretrained encoder {p} (sha256={enc_sha[:12]})", flush=True)

    # Freeze unused T5 encoder blocks (we pass pose encoder_outputs); keep
    # shared/decoder embeddings and lm_head trainable.
    shared_ids = {id(model.t5.get_input_embeddings().weight), id(model.t5.get_output_embeddings().weight)}
    for p in model.t5.encoder.parameters():
        if id(p) not in shared_ids:
            p.requires_grad = False
    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False

    enc_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("t5.")
    ]
    dec_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("t5.")
    ]
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.enc_lr})
    if dec_params:
        param_groups.append({"params": dec_params, "lr": args.dec_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    def lr_lambda(epoch: int) -> float:
        if args.warmup_epochs > 0 and epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        t = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    best_score = -1e9
    best_epoch = 0
    best_val = None
    best_path = save_dir / "best_checkpoint.pt"
    history = []

    print(
        f"Trainable params: enc/adapter={sum(p.numel() for p in enc_params):,}, "
        f"t5_dec={sum(p.numel() for p in dec_params):,}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        t5_frozen = epoch <= args.freeze_t5_epochs
        for p in dec_params:
            p.requires_grad = not t5_frozen

        model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_con = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (src, src_pad, _, labels, _, norm_texts, emb_batch) in enumerate(
            tqdm(train_loader, desc=f"  ep{epoch}", leave=False)
        ):
            src = src.to(device, non_blocking=True)
            src_pad = src_pad.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=args.amp):
                ce_loss, memory, mem_pad = model(src, src_pad, labels)
                loss = ce_loss
                con_val = 0.0
                if args.aux_con_weight > 0 and emb_batch is not None and src.size(0) >= 2:
                    con_loss = model.aux_contrastive_loss(
                        memory, mem_pad, emb_batch.to(device, non_blocking=True), norm_texts,
                    )
                    loss = loss + args.aux_con_weight * con_loss
                    con_val = float(con_loss.item())

            scaler.scale(loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item())
            total_ce += float(ce_loss.item())
            total_con += con_val

        scheduler.step()
        val_real, _, _ = evaluate_split(
            model, val_loader, tokenizer, device,
            max_new_tokens=args.max_tgt, num_beams=args.num_beams, ablate_visual="none",
        )
        val_zero, _, _ = evaluate_split(
            model, val_loader, tokenizer, device,
            max_new_tokens=args.max_tgt, num_beams=args.num_beams, ablate_visual="zero",
        )
        bleu_gap = float(val_real["bleu"]) - float(val_zero["bleu"])
        score = float(val_real["bleu"])
        elapsed = time.monotonic() - t0
        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            best_val = {"real": val_real, "zero": val_zero, "bleu_gap": bleu_gap}
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "config": {
                    "t5_model": args.t5_model,
                    "input_dim": input_dim,
                    "hidden_dim": args.hidden_dim,
                    "enc_layers": args.enc_layers,
                    "num_heads": args.num_heads,
                    "conv_kernel": args.conv_kernel,
                    "temporal_downsample": args.temporal_downsample,
                    "canonical_features": bool(args.canonical_features),
                    "max_src": args.max_src,
                    "max_tgt": args.max_tgt,
                    "aux_text_dim": aux_text_dim,
                    "pretrained_encoder_sha256": enc_sha,
                },
                "normalization": {"mean": mean.tolist(), "std": std.tolist()},
                "val": best_val,
            }, best_path)

        row = {
            "epoch": epoch,
            "loss": total_loss / max(len(train_loader), 1),
            "ce_loss": total_ce / max(len(train_loader), 1),
            "con_loss": total_con / max(len(train_loader), 1),
            "t5_frozen": t5_frozen,
            "val_real": val_real,
            "val_zero": val_zero,
            "bleu_gap": bleu_gap,
            "elapsed_s": elapsed,
        }
        history.append(row)
        mark = " *" if is_best else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs}  ce={row['ce_loss']:.3f} con={row['con_loss']:.3f}  "
            f"val_real={val_real['bleu']:.2f} (B1={val_real['bleu_1']:.1f} WER={val_real['wer']*100:.1f}% u={val_real['unique_preds']})  "
            f"val_zero={val_zero['bleu']:.2f} (gap={bleu_gap:+.2f})  {elapsed:.0f}s{mark}",
            flush=True,
        )

    test_results = {}
    if args.eval_test and has_test and best_path.is_file():
        ckpt = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        test_ds = Pose2T5Dataset(
            args.data, "test", tokenizer,
            max_src=args.max_src, max_tgt=args.max_tgt, mean=mean, std=std,
            canonical_features=args.canonical_features,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_pose2t5, num_workers=args.num_workers,
        )
        for mode in ("none", "zero", "shuffle"):
            m, preds, refs = evaluate_split(
                model, test_loader, tokenizer, device,
                max_new_tokens=args.max_tgt, num_beams=args.num_beams, ablate_visual=mode,
            )
            test_results[mode] = m
            print(
                f"TEST [{mode:7s}] n={m['num_examples']}  BLEU-4={m['bleu']:.2f}  "
                f"BLEU-1={m['bleu_1']:.2f}  WER={m['wer']*100:.2f}%  unique={m['unique_preds']}",
                flush=True,
            )
            if mode == "none":
                pred_path = save_dir / "test_real_pred.jsonl"
                with pred_path.open("w", encoding="utf-8") as fh:
                    for p, r in zip(preds, refs):
                        fh.write(json.dumps({"prediction": p, "reference": r}, ensure_ascii=False) + "\n")

    summary = {
        "source": "train_pose2t5",
        "config": vars(args),
        "best_epoch": best_epoch,
        "best_val": best_val,
        "test": test_results,
        "history": history,
    }
    (save_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
