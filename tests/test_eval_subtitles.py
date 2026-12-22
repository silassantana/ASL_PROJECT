"""Unit tests for scripts/eval_video_vs_subtitles.py (no GPU or network required)."""

from __future__ import annotations

import json

import numpy as np

from scripts.eval_video_vs_subtitles import (
    _filter_spans_by_hands,
    align_pred_srt_to_refs,
    align_pred_srt_with_unmatched,
    main as eval_main,
    merge_cues,
    parse_subtitles,
)


def test_parse_srt_and_vtt_clean_tags_and_duplicates(tmp_path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello world.\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n[Music]\n\n"
        "3\n00:00:04,200 --> 00:00:06,500\n<i>How are you?</i>\n\n"
        "4\n00:00:06,500 --> 00:00:08,000\nHow are you?\n",
        encoding="utf-8",
    )
    cues = parse_subtitles(srt)
    # Standard .srt keeps repeated cues verbatim so looping predictions are not dropped
    assert len(cues) == 3
    assert cues[0]["text"] == "Hello world."
    assert cues[1]["text"] == "How are you?"
    assert cues[2]["text"] == "How are you?"

    # Multi-line rolling YouTube WebVTT captions strip full suffix/prefix overlap
    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000 align:start position:0%\n"
        "<c>Hello</c> everyone\n"
        "My name is Alex\n\n"
        "00:00:03.000 --> 00:00:05.000\n"
        "Hello everyone\n"
        "My name is Alex\n"
        "Welcome back!\n",
        encoding="utf-8",
    )
    vcues = parse_subtitles(vtt)
    assert len(vcues) == 2
    assert vcues[0]["text"] == "Hello everyone My name is Alex"
    assert vcues[1]["text"] == "Welcome back!"


def test_merge_cues_and_align_pred_srt(tmp_path):
    cues = [
        {"start_s": 0.0, "end_s": 2.0, "text": "My name is"},
        {"start_s": 2.1, "end_s": 4.0, "text": "Alex."},
        {"start_s": 6.0, "end_s": 8.0, "text": "Nice to meet you."},
    ]
    merged = merge_cues(cues, max_seg_s=10.0, max_gap_s=1.0, min_seg_s=1.0)
    assert len(merged) == 2
    assert merged[0]["text"] == "My name is Alex."
    assert merged[1]["text"] == "Nice to meet you."

    preds = [{"start_s": 0.5, "end_s": 4.5, "text": "My name is Alex"}]
    aligned = align_pred_srt_to_refs(preds, merged)
    assert aligned[0]["prediction"] == "My name is Alex"
    assert aligned[1]["prediction"] == ""

    # A cue that slightly overlaps a neighbor only lands in the span with larger overlap
    boundary_preds = [
        {"start_s": 0.0, "end_s": 2.0, "text": "My name"},
        {"start_s": 2.0, "end_s": 6.2, "text": "is Alex."},
        {"start_s": 6.3, "end_s": 8.0, "text": "Nice to meet you."},
        {"start_s": 12.0, "end_s": 14.0, "text": "Phantom hallucination."},
    ]
    aligned_b, unmatched_b = align_pred_srt_with_unmatched(boundary_preds, merged)
    assert aligned_b[0]["prediction"] == "My name is Alex."
    assert aligned_b[1]["prediction"] == "Nice to meet you."
    assert len(unmatched_b) == 1
    assert unmatched_b[0]["text"] == "Phantom hallucination."


def test_eval_cli_unmatched_preds_penalized_by_stream_metrics(tmp_path):
    pred = tmp_path / "pred.srt"
    ref = tmp_path / "ref.srt"
    pred.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nIn this clip we talk about footwork.\n\n"
        "2\n00:00:20,000 --> 00:00:24,000\nextra hallucinated words\n",
        encoding="utf-8",
    )
    ref.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nIn this clip we talk about footwork.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    rc = eval_main([
        "--name", "demo",
        "--pred-srt", str(pred),
        "--subtitles", str(ref),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    block = summary["videos"][0]["ablations"]["none"]
    m = block["metrics"]
    assert m["bleu"] > 99.0
    assert m["unmatched_pred_count"] == 1
    assert m["unmatched_pred_words"] == 3
    assert m["stream"]["wer"] > 0.0
    assert m["stream"]["bleu"] < 99.0
    assert "Unmatched predictions (1)" in (out_dir / "report.md").read_text(encoding="utf-8")


def test_pred_srt_and_model_share_hand_visibility_filter(tmp_path):
    times = np.linspace(0.0, 10.0, 101)
    scores = np.zeros((101, 133), dtype=np.float32)
    # Hands visible only in [0, 5s]
    scores[:51, 91:112] = 0.9
    feats_path = tmp_path / "feats.npz"
    np.savez(feats_path, keypoints=np.zeros((101, 133, 2), dtype=np.float32), scores=scores, times=times)

    spans = [
        {"start_s": 0.0, "end_s": 4.0, "text": "Signing here."},
        {"start_s": 6.0, "end_s": 9.0, "text": "Music title card."},
    ]
    active, skipped = _filter_spans_by_hands(scores, times, spans, min_hand_frac=0.25)
    assert len(active) == 1
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "low_hand_frac"

    pred = tmp_path / "pred.srt"
    ref = tmp_path / "ref.srt"
    pred.write_text("1\n00:00:00,000 --> 00:00:04,000\nWe are signing right here.\n", encoding="utf-8")
    ref.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nWe are signing right here.\n\n"
        "2\n00:00:06,000 --> 00:00:09,000\nMusic title card.\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "name": "filtered",
        "subtitles": str(ref),
        "pred_srt": str(pred),
        "features": str(feats_path),
    }]), encoding="utf-8")
    out_dir = tmp_path / "eval_filtered"
    rc = eval_main(["--manifest", str(manifest), "--min-hand-frac", "0.25", "--out-dir", str(out_dir)])
    assert rc == 0
    v = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["videos"][0]
    assert v["total_ref_spans"] == 2
    assert len(v["skipped_spans"]) == 1
    assert v["span_filter"] == "min_hand_frac=0.25"
    assert v["ablations"]["none"]["metrics"]["num_examples"] == 1
    assert v["ablations"]["none"]["metrics"]["bleu"] > 99.0


def test_corpus_stream_does_not_interleave_multi_video_timestamps(tmp_path):
    entries = []
    for name, text in [
        ("vid_a", "the quick brown fox jumps over the lazy dog"),
        ("vid_b", "american sign language translation uses hands and face"),
    ]:
        srt = tmp_path / f"{name}.srt"
        srt.write_text(f"1\n00:00:00,000 --> 00:00:04,000\n{text}\n", encoding="utf-8")
        entries.append({"name": name, "subtitles": str(srt), "pred_srt": str(srt)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    out_dir = tmp_path / "eval_multi"
    rc = eval_main(["--manifest", str(manifest), "--out-dir", str(out_dir)])
    assert rc == 0
    corpus = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["corpus"]["none"]
    assert corpus["stream"]["wer"] == 0.0
    assert corpus["stream"]["bleu"] > 99.0
    assert "Bottom" not in (out_dir / "report.md").read_text(encoding="utf-8")
