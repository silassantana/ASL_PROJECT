"""Standalone MoGloss-compatible pose -> T5-base translator.

Implements the clean ``MotionEncoder -> Linear -> T5`` architecture from
Hong & Košecká (MoGloss, arXiv:2611.25333, MIT license) directly inside
``ASL_PROJECT`` so both our own future checkpoints and MoGloss-format
research checkpoints load with ``strict=True`` and zero external repo clones.

License notice:
  * Code in this module is MIT-licensed.
  * Released third-party weights in ``HenryH101/MoGloss`` are
    ``cc-by-nc-4.0`` (non-commercial research only).  Verify upstream dataset
    and weight licenses before any commercial deployment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rtmpose_features import FRAME_DIM

RESEARCH_CHECKPOINTS = {
    "all_data": "weights/mogloss/setting_b/translation/mmm_joint/all_data.pt",
    "finetune_how2sign": "weights/mogloss/setting_a/translation/mmm_joint/finetune_how2sign.pt",
    "finetune_openasl": "weights/mogloss/setting_a/translation/mmm_joint/finetune_openasl.pt",
    "finetune_stem": "weights/mogloss/setting_a/translation/mmm_joint/finetune_stem.pt",
    "youtube_asl": "weights/mogloss/setting_a/translation/mmm_joint/youtube_asl_pretrain.pt",
}
DEFAULT_T5_NAME = "google-t5/t5-base"
DEFAULT_MAX_FRAMES = 1024


class MotionEncoder(nn.Module):
    """Per-frame 207-dim RTMPose encoder matching MoGloss checkpoint keys."""

    def __init__(
        self,
        din: int = FRAME_DIM,
        d: int = 1024,
        layers: int = 16,
        heads: int = 16,
        max_len: int = 1032,
        drop: float = 0.1,
    ):
        super().__init__()
        self.inp = nn.Linear(din, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, drop, batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode ``x (B, L, din)`` with boolean ``mask (B, L)`` (``True`` = valid)."""
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        h = self.inp(x) + self.pos(positions)
        return self.norm(self.enc(h, src_key_padding_mask=~mask))


class MoGlossTranslator(nn.Module):
    """``MotionEncoder -> Linear -> T5`` translator matching MoGloss checkpoints."""

    def __init__(
        self,
        din: int = FRAME_DIM,
        d: int = 1024,
        layers: int = 16,
        heads: int = 16,
        max_len: int = 1032,
        *,
        t5_config=None,
        t5_name: str = DEFAULT_T5_NAME,
    ):
        super().__init__()
        from transformers import T5Config, T5ForConditionalGeneration

        self.enc = MotionEncoder(din=din, d=d, layers=layers, heads=heads, max_len=max_len)
        self.register_buffer("mu", torch.zeros(din, dtype=torch.float32))
        self.register_buffer("sd", torch.ones(din, dtype=torch.float32))
        if t5_config is not None:
            self.t5 = T5ForConditionalGeneration(t5_config)
        else:
            self.t5 = T5ForConditionalGeneration(T5Config.from_pretrained(t5_name))
        self.proj = nn.Linear(d, int(self.t5.config.d_model))

    def _encode_to_t5(self, x: torch.Tensor, mask: torch.Tensor):
        normed = (x - self.mu) / self.sd
        h = self.proj(self.enc.encode(normed, mask))
        return self.t5.encoder(
            inputs_embeds=h,
            attention_mask=mask.long(),
            return_dict=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        enc_out = self._encode_to_t5(x, mask)
        return self.t5(
            encoder_outputs=enc_out,
            attention_mask=mask.long(),
            labels=labels,
        ).loss

    @torch.no_grad()
    def generate(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        tokenizer,
        *,
        num_beams: int = 4,
        max_new_tokens: int = 64,
        no_repeat_ngram_size: int = 0,
        repetition_penalty: float = 1.0,
    ) -> list[str]:
        from transformers.modeling_outputs import BaseModelOutput

        enc_out = self._encode_to_t5(x, mask)
        gen_kwargs = {
            "encoder_outputs": BaseModelOutput(last_hidden_state=enc_out.last_hidden_state),
            "attention_mask": mask.long(),
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        if repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        out_ids = self.t5.generate(**gen_kwargs)
        return tokenizer.batch_decode(out_ids, skip_special_tokens=True)


def download_research_checkpoint(variant: str = "all_data", cache_dir: str | Path = ".") -> Path:
    """Download a MoGloss checkpoint (``cc-by-nc-4.0``, research only) from HF Hub."""
    if variant not in RESEARCH_CHECKPOINTS:
        raise ValueError(
            f"unknown variant {variant!r}; choose from {sorted(RESEARCH_CHECKPOINTS)}"
        )
    from huggingface_hub import hf_hub_download

    print(
        f"[notice] Downloading HenryH101/MoGloss '{variant}' "
        "(cc-by-nc-4.0 — non-commercial research use only).",
        flush=True,
    )
    path = hf_hub_download(
        repo_id="HenryH101/MoGloss",
        repo_type="dataset",
        filename=RESEARCH_CHECKPOINTS[variant],
        local_dir=str(cache_dir),
    )
    return Path(path)


def load_mogloss_translator(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    t5_name: str = DEFAULT_T5_NAME,
) -> tuple[MoGlossTranslator, object, dict]:
    """Load a MoGloss-format checkpoint and matching T5 tokenizer."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"{path} is not a MoGloss checkpoint (expected 'model' and 'config')")
    cfg = ckpt["config"]
    model = MoGlossTranslator(
        din=int(cfg.get("din", FRAME_DIM)),
        d=int(cfg["d"]),
        layers=int(cfg["layers"]),
        heads=int(cfg["heads"]),
        max_len=int(cfg["max_len"]),
        t5_name=t5_name,
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(t5_name)
    return model, tokenizer, cfg


def ablate_features(features: np.ndarray, mode: str = "none", seed: int = 42) -> np.ndarray:
    """Apply grounding ablation (``none``, ``zero``, or ``shuffle``) to ``(T, 207)`` features."""
    arr = np.asarray(features, dtype=np.float32)
    if mode == "none":
        return arr
    if mode == "zero":
        return np.zeros_like(arr)
    if mode == "shuffle":
        if len(arr) <= 1:
            return arr.copy()
        rng = np.random.RandomState(int(seed))
        return arr[rng.permutation(len(arr))].copy()
    raise ValueError(f"unknown visual ablation {mode!r} (expected none, zero, or shuffle)")


@torch.no_grad()
def translate_features(
    model: MoGlossTranslator,
    tokenizer,
    features: np.ndarray,
    device: str | torch.device,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    num_beams: int = 4,
    max_new_tokens: int = 64,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    ablate_visual: str = "none",
    seed: int = 42,
    use_amp: bool = True,
) -> str:
    """Translate a single ``(T, 207)`` RTMPose feature array into English text."""
    arr = np.asarray(features, dtype=np.float32)[:max_frames]
    if arr.ndim != 2 or arr.shape[1] != FRAME_DIM:
        raise ValueError(f"expected features (T, {FRAME_DIM}), got {arr.shape}")
    if len(arr) == 0:
        return ""
    arr = ablate_features(arr, mode=ablate_visual, seed=seed)
    dev = torch.device(device)
    xt = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(dev)
    mt = torch.ones(1, len(arr), dtype=torch.bool, device=dev)
    amp_enabled = use_amp and dev.type == "cuda"
    dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    gen_kwargs = {
        "num_beams": num_beams,
        "max_new_tokens": max_new_tokens,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "repetition_penalty": repetition_penalty,
    }
    if amp_enabled:
        with torch.autocast("cuda", dtype=dtype):
            return model.generate(xt, mt, tokenizer, **gen_kwargs)[0]
    return model.generate(xt, mt, tokenizer, **gen_kwargs)[0]
