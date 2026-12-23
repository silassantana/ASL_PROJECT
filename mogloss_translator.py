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

from contextlib import contextmanager, nullcontext
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rtmpose_features import FRAME_DIM

_MULTI_QUOTE_RE = re.compile(r'"{2,}')
_STORY_LEAK_RE = re.compile(
    r"\b(?:said\s+(?:mr|mrs|ms|miss)\.|wonka|teavee|little old lady)\b",
    re.IGNORECASE,
)
_QUANTIZED_FORMAT = "mogloss_cpu_per_channel_int8_v1"


@contextmanager
def _mha_fastpath_disabled():
    """Temporarily disable nn.MultiheadAttention's fast path (see quantized encoder)."""
    mha = getattr(torch.backends, "mha", None)
    getter = getattr(mha, "get_fastpath_enabled", None)
    setter = getattr(mha, "set_fastpath_enabled", None)
    if getter is None or setter is None:
        yield
        return
    previous = bool(getter())
    if previous:
        setter(False)
    try:
        yield
    finally:
        if previous:
            setter(True)


def has_quote_artifact(text: str) -> bool:
    """Return True if raw model output contains CSV-escaped double quotes (e.g. ``\"\"\"``)."""
    raw = str(text).strip()
    return '""' in raw or (raw.startswith('"') and raw.endswith('"') and len(raw) > 2)


def has_story_leak(text: str) -> bool:
    """Return True if output matches known storybook hallucination phrases from training data."""
    return bool(_STORY_LEAK_RE.search(str(text)))


def clean_translation_text(text: str) -> str:
    """Clean CSV-escaped quote artifacts (``\"\"\"...\"\"\"`` -> clean text) and extra spaces."""
    s = str(text).strip()
    if not s:
        return ""
    s = _MULTI_QUOTE_RE.sub('"', s)
    # Strip redundant matching outer quotes left behind by CSV-escaped captions
    while len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1].strip()
        if inner.count('"') % 2 == 0:
            s = inner
        else:
            break
    s = re.sub(r"\s+", " ", s).strip()
    return s


def should_abstain(
    result: dict,
    *,
    min_confidence: float = 0.0,
    flag_quote_leaks: bool = False,
    flag_story_leaks: bool = False,
) -> tuple[bool, str]:
    """Decide whether to abstain/flag a scored translation result."""
    reasons: list[str] = []
    prob = result.get("mean_token_prob")
    if min_confidence > 0.0 and prob is not None and prob < min_confidence:
        reasons.append(f"low_confidence({prob:.3f}<{min_confidence:.3f})")
    if flag_story_leaks and result.get("story_leak"):
        reasons.append("story_leak")
    if flag_quote_leaks and result.get("quote_artifact"):
        reasons.append("quote_artifact")
    return (bool(reasons), ",".join(reasons))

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
        # Set by quantize_mogloss_translator(): quantized Linear exposes
        # .weight as a method, which breaks nn.MultiheadAttention's fast path.
        self._quantized_encoder = False

    def _encode_to_t5(self, x: torch.Tensor, mask: torch.Tensor):
        ctx = _mha_fastpath_disabled() if getattr(self, "_quantized_encoder", False) else nullcontext()
        with ctx:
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
    def generate_with_scores(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        tokenizer,
        *,
        num_beams: int = 4,
        max_new_tokens: int = 64,
        no_repeat_ngram_size: int = 0,
        repetition_penalty: float = 1.0,
        clean_quotes: bool = True,
    ) -> list[dict]:
        """Generate translations along with length-normalized sequence confidence scores."""
        from transformers.modeling_outputs import BaseModelOutput

        enc_out = self._encode_to_t5(x, mask)
        gen_kwargs = {
            "encoder_outputs": BaseModelOutput(last_hidden_state=enc_out.last_hidden_state),
            "attention_mask": mask.long(),
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if no_repeat_ngram_size > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        if repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty

        out = self.t5.generate(**gen_kwargs)
        raw_texts = tokenizer.batch_decode(out.sequences, skip_special_tokens=True)

        seq_scores: list[float | None]
        if getattr(out, "sequences_scores", None) is not None:
            seq_scores = [float(s) for s in out.sequences_scores.detach().float().cpu().tolist()]
        elif getattr(out, "scores", None):
            # Greedy / non-beam fallback: mean chosen-token log-prob
            trans = self.t5.compute_transition_scores(
                out.sequences, out.scores, normalize_logits=True
            ).detach().float().cpu()
            seq_scores = []
            for row in trans:
                finite = row[torch.isfinite(row)]
                seq_scores.append(float(finite.mean().item()) if finite.numel() > 0 else None)
        else:
            seq_scores = [None] * len(raw_texts)

        results: list[dict] = []
        for raw, lp in zip(raw_texts, seq_scores):
            raw_s = raw.strip()
            q_art = has_quote_artifact(raw_s)
            cleaned = clean_translation_text(raw_s) if clean_quotes else raw_s
            leak = has_story_leak(raw_s)
            prob = float(math.exp(min(lp, 0.0))) if (lp is not None and math.isfinite(lp)) else None
            results.append({
                "text": cleaned,
                "raw_text": raw_s,
                "sequence_score": lp,
                "mean_token_prob": prob,
                "quote_artifact": q_art,
                "story_leak": leak,
            })
        return results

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
    quantize: bool = False,
) -> tuple[MoGlossTranslator, object, dict]:
    """Load a MoGloss-format checkpoint and matching T5 tokenizer.

    ``quantize=True`` enables opt-in per-channel dynamic int8 CPU inference.
    The default (False) remains the exact fp32 checkpoint path.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if quantize and torch.device(device).type != "cpu":
        raise ValueError("quantize=True requires a CPU device (dynamic int8 is CPU-only)")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("format") == _QUANTIZED_FORMAT:
        if torch.device(device).type != "cpu":
            raise ValueError("quantized MoGloss checkpoints are CPU-only")
        qmodel = ckpt.get("model")
        if not isinstance(qmodel, MoGlossTranslator):
            raise TypeError("quantized checkpoint does not contain a MoGlossTranslator")
        qmodel.to("cpu").eval()
        qmodel._quantized_encoder = _has_quantized_linear(qmodel.enc)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(ckpt.get("t5_name", t5_name))
        return qmodel, tokenizer, ckpt.get("config", {})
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
    if quantize:
        model = quantize_mogloss_translator(model)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(t5_name)
    return model, tokenizer, cfg


def _has_quantized_linear(module: nn.Module) -> bool:
    try:
        from torch.ao.nn.quantized.dynamic.modules.linear import Linear as DynamicQuantLinear
    except ImportError:
        return False
    return any(isinstance(m, DynamicQuantLinear) for m in module.modules())


def quantize_mogloss_translator(
    model: MoGlossTranslator,
    *,
    scope: str = "all",
) -> MoGlossTranslator:
    """Return a per-channel dynamic-int8 CPU copy/replacement of ``model``.

    ``scope`` is ``"all"`` (MotionEncoder + T5), ``"encoder"``, or ``"t5"``.
    Dynamic int8 quantization is CPU-only. Use fp32 (the default loader path)
    as the quality reference; a pre-quantized checkpoint can be stored with
    :func:`save_quantized_mogloss_translator` to avoid conversion at load time.
    """
    if not isinstance(model, MoGlossTranslator):
        raise TypeError("quantize_mogloss_translator expects a MoGlossTranslator")
    if scope not in ("all", "encoder", "t5"):
        raise ValueError("scope must be 'all', 'encoder', or 't5'")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("quantize_mogloss_translator is CPU-only")

    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic

    qconfig = {nn.Linear: per_channel_dynamic_qconfig}
    if scope == "all":
        qmodel = quantize_dynamic(model, qconfig)
    else:
        qmodel = model
        if scope == "encoder":
            qmodel.enc = quantize_dynamic(qmodel.enc, qconfig)
        else:
            qmodel.t5 = quantize_dynamic(qmodel.t5, qconfig)
    qmodel.eval()
    qmodel._quantized_encoder = scope in ("all", "encoder") and _has_quantized_linear(qmodel.enc)
    return qmodel


def save_quantized_mogloss_translator(
    model: MoGlossTranslator,
    path: str | Path,
    *,
    config: dict | None = None,
    t5_name: str = DEFAULT_T5_NAME,
) -> Path:
    """Save a per-channel dynamic-int8 model for fast CPU reload.

    The checkpoint is a pickled model (trusted local input only), not a raw
    state_dict. Load it with :func:`load_quantized_mogloss_translator`.
    """
    if not isinstance(model, MoGlossTranslator) or not _has_quantized_linear(model):
        raise ValueError("expected a quantized MoGlossTranslator")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": _QUANTIZED_FORMAT,
            "model": model,
            "config": config or {},
            "t5_name": t5_name,
        },
        out,
    )
    return out


def load_quantized_mogloss_translator(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    tokenizer=None,
    t5_name: str = DEFAULT_T5_NAME,
) -> tuple[MoGlossTranslator, object, dict]:
    """Load a model saved by :func:`save_quantized_mogloss_translator`.

    Pass ``tokenizer`` to avoid downloading the T5 tokenizer (useful in tests).
    """
    if torch.device(device).type != "cpu":
        raise ValueError("quantized MoGloss checkpoints are CPU-only")
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != _QUANTIZED_FORMAT:
        raise ValueError(f"{path} is not a {_QUANTIZED_FORMAT} checkpoint")
    model = payload["model"]
    if not isinstance(model, MoGlossTranslator):
        raise TypeError("quantized checkpoint does not contain a MoGlossTranslator")
    model.to("cpu").eval()
    model._quantized_encoder = _has_quantized_linear(model.enc)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(payload.get("t5_name", t5_name))
    return model, tokenizer, payload.get("config", {})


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
def translate_features_with_scores(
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
    clean_quotes: bool = True,
) -> dict:
    """Translate a single ``(T, 207)`` array and return text plus confidence/artifact metadata."""
    arr = np.asarray(features, dtype=np.float32)[:max_frames]
    if arr.ndim != 2 or arr.shape[1] != FRAME_DIM:
        raise ValueError(f"expected features (T, {FRAME_DIM}), got {arr.shape}")
    if len(arr) == 0:
        return {
            "text": "",
            "raw_text": "",
            "sequence_score": None,
            "mean_token_prob": None,
            "quote_artifact": False,
            "story_leak": False,
        }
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
        "clean_quotes": clean_quotes,
    }
    if amp_enabled:
        with torch.autocast("cuda", dtype=dtype):
            return model.generate_with_scores(xt, mt, tokenizer, **gen_kwargs)[0]
    return model.generate_with_scores(xt, mt, tokenizer, **gen_kwargs)[0]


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
