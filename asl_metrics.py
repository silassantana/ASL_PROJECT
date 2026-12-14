"""Scoring helpers for the landmark -> English seq2seq baseline.

The model is word-level and trains on lower-cased text with punctuation removed
(see ``train_seq2seq_diagnostic.tokenize``).  To keep evaluation honest, both
predictions and references are normalised the same way before scoring.

Reported metrics:

* ``bleu``   -- SacreBLEU BLEU-4 (0-100), ``tokenize="none"`` on normalised
                whitespace-separated tokens;
* ``bleu_1`` -- SacreBLEU BLEU-1 (0-100), same normalisation;
* ``wer``    -- jiwer WER as a fraction (0.0 = perfect).

Because punctuation and case are normalised away, these are **not** directly
comparable with case-sensitive SacreBLEU-13a numbers in the sign-language
translation literature.  The normalisation is part of the reported contract.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_TOKEN_RE = re.compile(r"[^a-z0-9' ]")


def normalize_text(text: str) -> str:
    """Lower-case and collapse punctuation the same way the training vocab does."""
    return " ".join(_TOKEN_RE.sub(" ", str(text).lower()).split())


def ensure_metrics_available() -> None:
    """Raise a helpful error early if optional scoring dependencies are absent."""
    try:
        import jiwer  # noqa: F401
        import sacrebleu  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "SacreBLEU and jiwer are required for evaluation. "
            "Install the training/eval extras with: pip install -e '.[train]'"
        ) from exc


def compute_metrics(predictions: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    """Compute normalised SacreBLEU (BLEU-4 and BLEU-1) and WER.

    Args:
        predictions: Model output strings, one per example.
        references: Reference English strings, one per example.

    Returns:
        ``{"bleu": float, "bleu_1": float, "wer": float, "num_examples": int}``.
        BLEU values are on the usual 0-100 scale; WER is a fraction.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions/references length mismatch: {len(predictions)} != {len(references)}"
        )
    if not references:
        raise ValueError("cannot compute metrics on an empty reference set")

    ensure_metrics_available()
    import jiwer
    from sacrebleu.metrics import BLEU

    preds = [normalize_text(p) for p in predictions]
    refs = [normalize_text(r) for r in references]

    bleu4 = BLEU(tokenize="none", smooth_method="exp", max_ngram_order=4)
    bleu1 = BLEU(tokenize="none", smooth_method="exp", max_ngram_order=1)
    bleu4_score = bleu4.corpus_score(preds, [refs])
    bleu1_score = bleu1.corpus_score(preds, [refs])
    wer_value = float(jiwer.wer(refs, preds))

    return {
        "bleu": float(bleu4_score.score),
        "bleu_1": float(bleu1_score.score),
        "wer": wer_value,
        "num_examples": len(refs),
    }
