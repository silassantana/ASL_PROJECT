# Local CPU translator app — 2026-12-23

A small, one-command, file-drop Gradio app for the research-preview translator.
It is a thin local wrapper around `scripts/translate_long_video.py`; it does not
call any remote service to translate a clip.

**Not a finished translator.** Outputs are often wrong and must never be used
for medical, legal, emergency, or other high-stakes communication, or as a
replacement for a qualified ASL interpreter.

## Install and run

```bash
pip install -e ".[rtmpose,app]"

python scripts/local_app.py \
  --checkpoint checkpoints/mogloss/weights/mogloss/setting_b/translation/mmm_joint/all_data.pt \
  --prebuilt-int8 checkpoints/mogloss_cpu_int8/all_data_perchannel_int8.pt
```

- Opens `http://127.0.0.1:7860` by default. `--host`, `--port`, and
  `--no-browser` are available.
- `--prebuilt-int8` is optional. Without it, selecting CPU int8 on a request
  loads the raw checkpoint and quantizes on demand (slow, ~30 s startup).
  With it, the app loads the 0.74 GB pre-quantized checkpoint (~4 s).
- The preview rejects clips longer than **120 s** by default, with a clear
  message, before starting pose extraction. Use `--max-clip-seconds N` at
  launch to change that (0 disables the guard; the 30-minute subprocess timeout
  still applies, so the full 23-minute CSK walkthrough is not suitable).
- The pre-quantized checkpoint is a pickled model (`weights_only=False`).
  Verify its SHA-256 before use; see the
  [quantization gate](CPU_QUANTIZATION_GATE_2026-12-22.md#trust-record-for-the-prequantized-checkpoint).
- The `app` extra pins `gradio>=6,<7`, `numpy<2`, and `pandas<3`; this keeps the
  existing MediaPipe optional extra's NumPy constraint satisfied. Gradio is
  not imported by the test suite unless installed.

## What the UI does

- Accepts an uploaded video file through a plain file picker (no browser video
  preview required); short clips, one signer, good lighting. This avoids
  Chrome's rejection of some valid CPU-decodable codecs: the How2Sign 360p
  validation clips are MPEG-4 Part 2 (`mp4v`), which the browser cannot play.
- Rejects clips over the preview duration limit before starting work.
- CPU int8 is the default precision; FP32 is a toggle.
- `mean_token_prob ≥ 0.45` default: low-confidence segments get a
  `[uncertain]` prefix in TXT and SRT. Set the slider to 0 to disable.
- Known storybook-leak phrases are flagged and prefixed (`--flag-story-leaks`).
- Quote cleanup is always on in the app invocation.
- Pause-based segmentation (`--smart-segment`) is available but off by default.
- Returns a timestamped transcript and a downloadable `.srt` file.
- One request runs at a time (`default_concurrency_limit=1`). No live camera,
  streaming, batching, or share link in this version.

## Privacy, safety, attribution

- Binds to localhost by default and launches with `share=False`;
  `analytics_enabled=False` on the Blocks UI.
- Uploaded clips and output files remain on the machine in Gradio/temp folders;
  the app code does not upload them. Do not expose the port publicly.
- The UI prominently states that outputs are often wrong and that this is not
  an interpreter.
- Model: **MoGloss `all_data.pt`**, Rui Hong & Jana Košecká,
  **CC BY-NC 4.0** (non-commercial research use only); data includes How2Sign
  and YouTube-ASL. Code is MIT. All MoGloss-derived artifacts remain Track A
  non-commercial.

## Validation done

- **106 CPU tests pass**, ruff clean; Gradio Blocks constructed; the local
  server returned HTTP 200 on a smoke launch.
- A real UI attempt uploaded the full **1,403 s (23.4 min)** CSK walkthrough,
  which took the old app past its 30-minute subprocess timeout and showed a
  generic error. The app now rejects that clip immediately with a clear
  duration message; a unit test covers the guard. Use a clip of at most 120 s
  (under 60 s is faster).
- A second UI attempt used the How2Sign 360p validation clips (`mp4v`): Chrome
  showed **“Video not playable”** before any translation. The uploader is now
  a file picker, so this browser-only preview limitation no longer blocks the
  pipeline. The 154 s clip (`_7uBzSGPQis...`) is still above the 120 s limit.
- End-to-end app call with the pre-quantized checkpoint on a 76 s How2Sign
  validation clip (`DwlVtUKfv3s-5-rgb_front.mp4`): **13 segments**, one flagged
  `[uncertain]` (`p=0.394 < 0.45`), SRT and JSON produced. Wall time **252.6 s**,
  of which **pose extraction was 181 s**. RTMPose extraction is the bottleneck,
  not the 0.74 GB MoGloss CPU model. Use clips under ~60 s for this preview.
- No Deaf-signer feedback has been collected yet; that is the next step.

## Files

- `scripts/local_app.py` — UI, command builder, runner.
- `tests/test_local_app.py` — command construction and smoke coverage.
- See [SIGNER_FEEDBACK_KIT_2026-12-23.md](SIGNER_FEEDBACK_KIT_2026-12-23.md)
  for the planned signer evaluation.
