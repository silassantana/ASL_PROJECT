"""CPU tests for the optional local Gradio app wrapper."""
from __future__ import annotations

from scripts.local_app import _status_markdown, _video_path, build_translation_command


def test_build_translation_command_int8_quantizes_on_demand(tmp_path):
    ckpt = tmp_path / "all_data.pt"
    ckpt.write_bytes(b"x")
    cmd = build_translation_command(
        video=tmp_path / "clip.mp4", checkpoint=ckpt, output_prefix=tmp_path / "out",
        precision="int8", prebuilt_int8=None, min_confidence=0.45,
        flag_story_leaks=True, smart_segment=False,
    )
    assert "--cpu-quantize" in cmd
    assert str(ckpt) in cmd
    assert cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--min-confidence") + 1] == "0.450"
    assert "--flag-story-leaks" in cmd
    assert "--smart-segment" not in cmd
    assert "--abstain-mode" in cmd


def test_build_translation_command_prebuilt_int8_and_fp32(tmp_path):
    raw = tmp_path / "all_data.pt"
    raw.write_bytes(b"x")
    pre = tmp_path / "int8.pt"
    pre.write_bytes(b"x")
    cmd = build_translation_command(
        video="clip.mp4", checkpoint=raw, output_prefix="out",
        precision="int8", prebuilt_int8=pre,
    )
    assert str(pre) in cmd and str(raw) not in cmd
    assert "--cpu-quantize" not in cmd
    assert "--smart-segment" in cmd
    assert cmd[cmd.index("--max-seg-s") + 1] == "20"
    assert cmd[cmd.index("--max-new-tokens") + 1] == "96"
    assert cmd[cmd.index("--no-repeat-ngram-size") + 1] == "3"
    assert cmd[cmd.index("--repetition-penalty") + 1] == "1.20"

    cmd_fp32 = build_translation_command(
        video="clip.mp4", checkpoint=raw, output_prefix="out",
        precision="fp32", prebuilt_int8=pre, flag_story_leaks=False,
    )
    assert str(raw) in cmd_fp32 and str(pre) not in cmd_fp32
    assert "--cpu-quantize" not in cmd_fp32
    assert "--flag-story-leaks" not in cmd_fp32


def test_status_markdown_counts_uncertain():
    md = _status_markdown(
        [{"abstained": True}, {"abstained": False}], 12.34, "int8", 0.45
    )
    assert "2" in md and "1/2" in md and "int8" in md and "12.3s" in md
    assert _status_markdown([], 1.0, "int8", 0.45) == (
        "No usable signing segments were found. Try a clearer, closer clip with the signer visible."
    )


def test_video_path_accepts_gradio_shapes(tmp_path):
    p = tmp_path / "clip.mp4"
    assert _video_path(str(p)) == p
    assert _video_path({"path": str(p)}) == p
    assert _video_path({"video": str(p)}) == p
    assert _video_path(None) is None


def test_long_clip_is_rejected_before_subprocess(tmp_path, monkeypatch):
    from scripts import local_app

    video = tmp_path / "long.mp4"
    video.write_bytes(b"x")
    ckpt = tmp_path / "all_data.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(local_app, "_video_duration_s", lambda _p: 1403.0)
    monkeypatch.setattr(local_app.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    try:
        local_app.run_translation(video=video, checkpoint=ckpt, precision="int8")
    except ValueError as exc:
        assert "1403s" in str(exc) and "120s" in str(exc)
    else:
        raise AssertionError("long clip was not rejected")


def test_build_demo_smoke():
    import pytest

    pytest.importorskip("gradio")
    from scripts.local_app import build_demo

    demo = build_demo(checkpoint="all_data.pt")
    assert hasattr(demo, "launch")
