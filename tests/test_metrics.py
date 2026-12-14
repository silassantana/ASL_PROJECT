"""Tests for the shared normalised BLEU / WER scoring helpers."""

from __future__ import annotations

import pytest

pytest.importorskip("sacrebleu")
pytest.importorskip("jiwer")

from asl_metrics import compute_metrics, normalize_text  # noqa: E402


LONG_REFS = [
    "The quick brown fox jumps over the lazy dog near the river bank",
    "A second reference sentence contains enough words for four gram matching",
]


def test_normalize_text_matches_training_tokenization():
    assert normalize_text("Hello, WORLD! It's 2026.") == "hello world it's 2026"
    assert normalize_text("  multiple   spaces  ") == "multiple spaces"


def test_perfect_predictions_score_full_marks():
    predictions = [ref.upper() + "!!!" for ref in LONG_REFS]
    metrics = compute_metrics(predictions, LONG_REFS)

    assert metrics["num_examples"] == 2
    assert metrics["bleu"] == pytest.approx(100.0)
    assert metrics["bleu_1"] == pytest.approx(100.0)
    assert metrics["wer"] == pytest.approx(0.0)


def test_wer_is_a_fraction_not_a_percentage():
    metrics = compute_metrics(
        ["the cat sat on the mat"],
        ["the dog sat on the mat"],
    )

    # one substitution out of six reference words
    assert metrics["wer"] == pytest.approx(1 / 6)
    assert 0.0 < metrics["bleu"] < 100.0


def test_length_mismatch_and_empty_reference_sets_raise():
    with pytest.raises(ValueError, match="length mismatch"):
        compute_metrics(["one"], ["one", "two"])
    with pytest.raises(ValueError, match="empty reference"):
        compute_metrics([], [])
