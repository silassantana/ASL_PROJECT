"""Unit tests for scripts/eval_video_vs_subtitles.py (no GPU or network required)."""

from __future__ import annotations

import json

from scripts.eval_video_vs_subtitles import (
    align_pred_srt_to_refs,
    main as eval_main,
    merge_cues,
    parse_subtitles,
)


def test_parse_srt_and_vtt_clean_tags_and_duplicates(tmp_path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nHello world.\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n[Music]\n\n"
        "3\n00:00:04,200 --> 00:00:06,500\n<i>How are you?</i>\n",
        encoding="utf-8",
    )
    cues = parse_subtitles(srt)
    assert len(cues) == 2
    assert cues[0]["text"] == "Hello world."
    assert cues[1]["text"] == "How are you?"

    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000 align:start position:0%\n"
        "<c>Hello</c> everyone\n\n"
        "00:00:03.000 --> 00:00:05.000\n"
        "Hello everyone\n"
        "Welcome back!\n",
        encoding="utf-8",
    )
    vcues = parse_subtitles(vtt)
    assert len(vcues) == 2
    assert vcues[0]["text"] == "Hello everyone"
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
    ]
    aligned_b = align_pred_srt_to_refs(boundary_preds, merged)
    assert aligned_b[0]["prediction"] == "My name is Alex."
    assert aligned_b[1]["prediction"] == "Nice to meet you."


def test_eval_cli_pred_srt_writes_summary_and_report(tmp_path):
    pred = tmp_path / "pred.srt"
    ref = tmp_path / "ref.srt"
    pred.write_text(
        "1\n00:00:00,000 --> 00:00:04,000\nIn this clip we talk about footwork.\n",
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
    assert summary["videos"][0]["ablations"]["none"]["metrics"]["bleu"] > 99.0
    assert (out_dir / "report.md").is_file()
