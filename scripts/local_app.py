#!/usr/bin/env python3
"""One-command local file-drop app for the MoGloss CPU translator.

Run:
    pip install -e ".[rtmpose,app]"
    python scripts/local_app.py --checkpoint path/to/all_data.pt

Optional: pass --prebuilt-int8 to use the 0.74 GB pre-quantized checkpoint
(or let the app quantize the raw checkpoint on demand). Everything runs on
127.0.0.1; no Gradio share link is created.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSLATE = ROOT / "scripts" / "translate_long_video.py"
MAX_CLIP_SECONDS = 120.0

SAFETY = (
    "**Research preview — outputs are often wrong.** This is not an interpreter and "
    "must not be used for medical, legal, emergency, or other high-stakes decisions. "
    "Do not rely on it for important conversations; use a qualified ASL interpreter. "
    "The video stays on this computer; the app binds to localhost and creates no share link."
)

ATTRIBUTION = (
    "Model: **MoGloss all_data.pt** by Rui Hong & Jana Košecká, "
    "**CC BY-NC 4.0** (non-commercial research use only). Data sources include "
    "How2Sign and YouTube-ASL; see the repository attribution/licence notes. "
    "Code: MIT. Confidence labels are a heuristic, not a guarantee of correctness."
)


def _video_path(value) -> Path | None:
    """Normalize the several file value shapes Gradio may pass to a Video input."""
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return Path(value)
    if isinstance(value, dict):
        for key in ("path", "video", "name"):
            found = value.get(key)
            if isinstance(found, (str, Path)):
                return Path(found)
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], (str, Path)):
        return Path(value[0])
    found = getattr(value, "path", None) or getattr(value, "name", None)
    return Path(found) if found else None


def _video_duration_s(path: str | Path) -> float | None:
    """Return clip duration in seconds when OpenCV can read it."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        return frames / fps if fps > 0 and frames > 0 else None
    finally:
        cap.release()


def build_translation_command(
    *,
    video: str | Path,
    checkpoint: str | Path,
    output_prefix: str | Path,
    precision: str = "int8",
    prebuilt_int8: str | Path | None = None,
    min_confidence: float = 0.45,
    flag_story_leaks: bool = True,
    smart_segment: bool = True,
    max_seg_s: float = 20.0,
    num_beams: int = 4,
    max_new_tokens: int = 96,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.2,
    python: str | None = None,
) -> list[str]:
    """Build the exact translate_long_video.py invocation used by the app."""
    if precision not in ("int8", "fp32"):
        raise ValueError("precision must be 'int8' or 'fp32'")
    raw_ckpt = Path(checkpoint)
    if precision == "int8" and prebuilt_int8:
        prebuilt = Path(prebuilt_int8)
        if not prebuilt.is_file():
            raise FileNotFoundError(f"pre-quantized checkpoint not found: {prebuilt}")
        checkpoint_path = prebuilt
        use_on_the_fly_quantization = False
    else:
        checkpoint_path = raw_ckpt
        use_on_the_fly_quantization = precision == "int8"
    cmd = [
        python or sys.executable,
        str(TRANSLATE),
        "--video", str(video),
        "--checkpoint", str(checkpoint_path),
        "--output-prefix", str(output_prefix),
        "--device", "cpu",
        "--min-confidence", f"{min_confidence:.3f}",
        "--abstain-mode", "prefix",
        "--num-beams", str(int(num_beams)),
        "--max-new-tokens", str(int(max_new_tokens)),
        "--no-repeat-ngram-size", str(int(no_repeat_ngram_size)),
        "--repetition-penalty", f"{float(repetition_penalty):.2f}",
    ]
    if flag_story_leaks:
        cmd.append("--flag-story-leaks")
    if smart_segment:
        cmd.extend(["--smart-segment", "--max-seg-s", f"{float(max_seg_s):g}"])
    if use_on_the_fly_quantization:
        cmd.append("--cpu-quantize")
    return cmd


def _status_markdown(segments: list[dict], elapsed_s: float, precision: str, min_confidence: float) -> str:
    n = len(segments)
    uncertain = sum(bool(s.get("abstained")) for s in segments)
    if n == 0:
        return "No usable signing segments were found. Try a clearer, closer clip with the signer visible."
    return (
        f"Completed **{n}** segment(s) in **{elapsed_s:.1f}s** on CPU (**{precision}**). "
        f"**{uncertain}/{n}** flagged `[uncertain]` "
        f"(threshold p ≥ {min_confidence:.2f}; 0 = off). "
        "Quote cleanup is always on."
    )


def run_translation(
    *,
    video: str | Path,
    checkpoint: str | Path,
    prebuilt_int8: str | Path | None = None,
    precision: str = "int8",
    min_confidence: float = 0.45,
    flag_story_leaks: bool = True,
    smart_segment: bool = True,
    max_seg_s: float = 20.0,
    max_new_tokens: int = 96,
    no_repeat_ngram_size: int = 3,
    repetition_penalty: float = 1.2,
    timeout_s: int = 1800,
    max_clip_seconds: float = MAX_CLIP_SECONDS,
) -> dict:
    """Run the local CLI and return transcript/SRT/status for the UI."""
    video_path = _video_path(video)
    if video_path is None or not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if max_clip_seconds > 0:
        duration = _video_duration_s(video_path)
        if duration is not None and duration > max_clip_seconds:
            raise ValueError(
                f"This clip is {duration:.0f}s, but the local preview accepts at most "
                f"{max_clip_seconds:.0f}s. Trim it to a shorter clip and upload again."
            )
    outdir = Path(tempfile.mkdtemp(prefix="asl_local_app_"))
    prefix = outdir / "transcript"
    cmd = build_translation_command(
        video=video_path, checkpoint=checkpoint_path, output_prefix=prefix,
        precision=precision, prebuilt_int8=prebuilt_int8,
        min_confidence=min_confidence, flag_story_leaks=flag_story_leaks,
        smart_segment=smart_segment, max_seg_s=max_seg_s,
        max_new_tokens=max_new_tokens,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
    )
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Translation exceeded the {timeout_s}s time limit. "
            "Trim the clip to a shorter span and try again."
        ) from exc
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1600:]
        raise RuntimeError(f"translation failed (exit {proc.returncode}):\n{tail}")
    txt_path = prefix.with_suffix(".txt")
    srt_path = prefix.with_suffix(".srt")
    json_path = prefix.with_suffix(".json")
    if not txt_path.exists() or not srt_path.exists():
        raise RuntimeError("translation finished but SRT/TXT output is missing")
    data = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    segments = data.get("segments", [])
    return {
        "transcript": txt_path.read_text(encoding="utf-8").strip(),
        "srt_path": str(srt_path),
        "json_path": str(json_path),
        "status": _status_markdown(segments, elapsed, precision, min_confidence),
        "elapsed_s": elapsed,
        "segments": segments,
    }


def build_demo(
    *,
    checkpoint: str | Path,
    prebuilt_int8: str | Path | None = None,
    max_clip_seconds: float = MAX_CLIP_SECONDS,
):
    """Construct the Gradio Blocks UI (imported lazily so tests need not install Gradio)."""
    import gradio as gr

    ckpt = str(Path(checkpoint))
    prebuilt = str(prebuilt_int8) if prebuilt_int8 else None

    def on_translate(video, precision, min_confidence, flag_story_leaks, smart_segment):
        try:
            result = run_translation(
                video=video, checkpoint=ckpt, prebuilt_int8=prebuilt,
                precision=precision, min_confidence=float(min_confidence),
                flag_story_leaks=bool(flag_story_leaks), smart_segment=bool(smart_segment),
                max_clip_seconds=max_clip_seconds,
            )
            return result["status"], result["transcript"], result["srt_path"]
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="ASL Local Translator — research preview", analytics_enabled=False) as demo:
        gr.Markdown("# ASL Local Translator\n### Research preview · CPU-only · your file stays local")
        gr.Markdown(SAFETY)
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.File(
                    file_count="single", file_types=["video"],
                    label="Upload a short ASL clip (one signer; browser preview not required)",
                )
                precision = gr.Radio(
                    [("CPU int8 — lower memory", "int8"), ("FP32 — best quality", "fp32")],
                    value="int8", label="Model precision",
                )
                with gr.Accordion("Decoding and confidence", open=True):
                    min_conf = gr.Slider(
                        0.0, 0.8, value=0.45, step=0.05,
                        label="Mark [uncertain] below mean_token_prob",
                    )
                    flag_story = gr.Checkbox(value=True, label="Flag known storybook leaks")
                    smart_seg = gr.Checkbox(
                        value=True,
                        label="Pause-based segmentation (max 20s; uncheck for fixed 6s)",
                    )
                button = gr.Button("Translate locally", variant="primary")
                limit = f"{max_clip_seconds:.0f}s" if max_clip_seconds > 0 else "no limit"
                gr.Markdown(
                    f"**Preview limit: {limit}**. Under ~60 s is fastest; trim longer videos first. "
                    "Some codecs (e.g. MPEG-4 Part 2) cannot preview in the browser; the file "
                    "picker still accepts them and OpenCV decodes them locally."
                )
            with gr.Column(scale=1):
                status = gr.Markdown("Upload a clip and press **Translate locally**.")
                transcript = gr.Textbox(label="Transcript with timestamps", lines=14, interactive=False)
                srt = gr.File(label="Download SRT")
        gr.Markdown("---")
        gr.Markdown(ATTRIBUTION)
        button.click(on_translate, inputs=[video, precision, min_conf, flag_story, smart_seg],
                     outputs=[status, transcript, srt])
    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Gradio app for MoGloss CPU translation")
    parser.add_argument("--checkpoint", required=True, help="Raw fp32 MoGloss all_data.pt")
    parser.add_argument("--prebuilt-int8", default="",
                        help="Optional pre-quantized 0.74 GB checkpoint; avoids conversion every run")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--max-clip-seconds", type=float, default=MAX_CLIP_SECONDS,
                        help="Reject clips longer than this before processing (0 = no limit)")
    args = parser.parse_args(argv)
    cp = Path(args.checkpoint)
    if not cp.is_file():
        raise SystemExit(f"checkpoint not found: {cp}")
    if args.prebuilt_int8 and not Path(args.prebuilt_int8).is_file():
        raise SystemExit(f"pre-quantized checkpoint not found: {args.prebuilt_int8}")
    try:
        demo = build_demo(
            checkpoint=cp, prebuilt_int8=args.prebuilt_int8 or None,
            max_clip_seconds=args.max_clip_seconds,
        )
    except ImportError as exc:
        raise SystemExit("Gradio is not installed. Run: pip install -e '.[rtmpose,app]'") from exc
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=False,
                inbrowser=not args.no_browser, max_file_size="500mb")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
