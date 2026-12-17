# ASL → English Translation

Continuous American Sign Language → English translation from MediaPipe
landmark trajectories. Pre-alpha research project, revived and actively
developed as of 2026-11.

[![CI](https://img.shields.io/github/actions/workflow/status/silassantana/ASL_PROJECT/ci.yml?branch=main&label=CI)](https://github.com/silassantana/ASL_PROJECT/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

The objective is a free, open-source translator: a deaf person signs, and a
hearing person who knows no sign language reads English. Signs are motion, so
the pipeline uses landmark trajectories rather than image embeddings. Real-time
or mobile operation would be nice later; the first goal is a reproducible
landmark → English model.

**There is no retained trained translator, no reproducible benchmark, and no
working webcam translator yet.** What exists is a real data pipeline, a
seq2seq baseline with evaluation and checkpointing, an experimental inference
path, and an honest record of what failed. See [RESULTS.md](RESULTS.md).

## Current status

| Component | State | Notes |
|---|---|---|
| How2Sign pose extraction (`extract_how2sign_poses.py`) | Working | Exact time-grid sampling from the official How2Sign video layout; atomic per-video caches |
| How2Sign official-split H5 (`build_how2sign_h5.py`) | Working | Preserves the official train/val/test split; train-only normalization statistics |
| YouTube-ASL extraction (`scrape_youtube_asl.py`) | Working | Timestamp-sampled pose + caption caches; old stride-based caches must be re-extracted |
| YouTube-ASL H5 builders (`build_youtube_asl_h5.py`, `build_segment_h5.py`) | Working | Video-level train/val split only — signer identity is not stored, so this is not signer-held-out |
| Masked-pose pretraining (`train_temporal_encoder.py`) | Working | Self-supervised encoder pretraining; `train_seq2seq.py` can initialize from its weights with `--pretrained-encoder` (optionally `--freeze-encoder`) |
| Seq2seq baseline (`train_seq2seq.py`) | Working baseline | Landmark → English; validation BLEU-4/WER, `metrics.json`, resumable checkpoints. No retained trained model |
| Evaluation (`scripts/evaluate_seq2seq.py`) | Working | SacreBLEU BLEU-4/BLEU-1 and jiwer WER; checkpoint normalization; visual ablations |
| Smoke test (`scripts/smoke_train.py`) | Working | CPU-only synthetic run; proves the train/decode path, not translation quality |
| Inference / webcam (`scripts/infer_landmarks.py`, `scripts/webcam_demo.py`) | Experimental | No real checkpoint behind them |
| MoGloss/How2Sign name-selection pilot | Separate research note | Corrected seed-0 retrain is paused at step 205; see [docs/MOGLOSS_NAME_PILOT.md](docs/MOGLOSS_NAME_PILOT.md) |
| Reproducible benchmark | None yet | See [RESULTS.md](RESULTS.md) and [ROADMAP.md](ROADMAP.md) |

The December 2026 cleanup removed the failed CLIP/I3D/gloss pipelines and the
derived gloss dictionary from the tree. Their post-mortem remains in
[docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md).

## Data representation

MediaPipe Holistic gives 142 landmarks: 33 pose, 21 left hand, 21 right hand,
and 67 face points. At three coordinates each that is **426 real values per
frame**. Extraction zero-pads each frame to 543 values, then stacks position,
velocity and acceleration into a `[T, 1629]` float32 tensor.

Both data paths now sample on a time grid. For a source at 24 fps and a target
of 15 fps, target frame `k` is the source frame nearest `k / 15` seconds — not
every second source frame. Timing metadata is stored in each `.npz`; the
YouTube builders reject old caches that lack it.

Because the padding is 117 values per stream, **351 of the 1,629 input
dimensions are always zero**. Trimming the representation to the 426 real
coordinates is [roadmap milestone 3](ROADMAP.md).

## Architecture

```text
How2Sign raw video ──┐
YouTube-ASL video ───┤
                     └─ MediaPipe Holistic (time-grid sampling)
                          └─ 142 landmarks × 3 coords = 426 values/frame
                               └─ padded to 543, then pos + vel + acc → [T, 1629]
                                    ├─ masked-pose pretraining (train_temporal_encoder.py)
                                    └─ seq2seq baseline (train_seq2seq.py)
                                        temporal conv encoder → Transformer encoder
                                        → Transformer decoder → English text
```

The seq2seq encoder defaults to training from scratch. Pass
`--pretrained-encoder checkpoints_temporal/best_encoder_weights.pt` to
initialize it from masked-pose pretraining, with optional `--freeze-encoder`;
the checkpoint records the encoder file's SHA-256 and freeze state. The legacy
CTC/gloss code was removed in the December 2026 cleanup.

## Quickstart

CPU-only tests need no dataset, checkpoint or GPU. CI covers Python 3.10–3.12.

```bash
git clone https://github.com/silassantana/ASL_PROJECT.git
cd ASL_PROJECT
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
make smoke
```

`make smoke` writes `runs/smoke/metrics.json` and `runs/smoke/model.pt` in under
a minute. It checks plumbing on synthetic poses; its numbers are not a
translation result.

### Current data path: How2Sign

The primary reproducible path uses the official How2Sign split. The data
directory must contain the official `how2sign_realigned_{train,val,test}.csv`
files and `raw_videos/<VIDEO_NAME>.mp4`. How2Sign is CC BY-NC 4.0 research-only;
obtain it from the official site — no data is included here.

```bash
pip install -e ".[mediapipe,train]"

python extract_how2sign_poses.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --splits train,val,test

python build_how2sign_h5.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --output how2sign_segments.h5

python train_seq2seq.py \
  --data how2sign_segments.h5 --save-dir runs/seq2seq_baseline \
  --epochs 10

python scripts/evaluate_seq2seq.py \
  --data how2sign_segments.h5 --checkpoint runs/seq2seq_baseline/best_checkpoint.pt \
  --split test --metrics-out runs/seq2seq_baseline/test_metrics.json
```

The evaluator checks that the H5 normalization matches the statistics stored
in the checkpoint, applies the checkpoint's `max_src` by default, and writes
the applied normalization source and a SHA-256 digest into the metrics JSON.

### YouTube-ASL alternative

```bash
python scrape_youtube_asl.py --ids youtube_asl_video_ids.txt \
  --output-dir ~/youtube_asl_poses --resume

python build_youtube_asl_h5.py --npz-dir ~/youtube_asl_poses \
  --output youtube_asl_poses.h5

python build_segment_h5.py --npz-dir ~/youtube_asl_poses \
  --output youtube_asl_segments.h5

# Optional: masked-pose pretraining, then initialize the seq2seq encoder.
python train_temporal_encoder.py --data youtube_asl_poses.h5 \
  --save-dir checkpoints_temporal --epochs 50

python train_seq2seq.py --data youtube_asl_segments.h5 \
  --save-dir runs/seq2seq_baseline \
  --pretrained-encoder checkpoints_temporal/best_encoder_weights.pt \
  --freeze-encoder --epochs 10
```

The segment builder only makes a video-level train/val split. It cannot make
claims about signer generalization because signer identity is not stored.
Caches written before the time-grid fix lack timing metadata and are rejected;
re-extract them before building new H5 files.

### Smoke inference

```bash
python scripts/infer_landmarks.py \
  --checkpoint runs/smoke/model.pt --npz path/to/poses.npz

pip install -e ".[mediapipe]"
python scripts/webcam_demo.py --checkpoint runs/smoke/model.pt --camera 0
```

Both are experimental; with the synthetic smoke checkpoint the decoded text is
meaningless. No trained translator is included.

## Project structure

| Path | What it is |
|---|---|
| `extract_how2sign_poses.py`, `how2sign_data.py` | How2Sign video → per-video time-grid landmark cache |
| `build_how2sign_h5.py` | Official-split segment H5 with train-only stats |
| `scrape_youtube_asl.py` | YouTube-ASL video → per-video `.npz` pose trajectory + caption + segments |
| `build_youtube_asl_h5.py`, `build_segment_h5.py` | YouTube-ASL video-level and segment H5 builders |
| `train_temporal_encoder.py` | Temporal convolution encoder + masked-pose pretraining (`TemporalPoseEncoder`, `BucketBatchSampler`) |
| `train_seq2seq.py`, `asl_metrics.py` | Landmark → English baseline, evaluation metrics and checkpoint contract |
| `scripts/` | CPU smoke test, inference CLI, evaluator, experimental webcam demo |
| `modal_baseline.py` | Optional Modal launcher for the baseline (requires explicit compute budget) |
| `tests/`, `.github/workflows/ci.yml` | CPU tests and CI |
| `docs/FAILED_APPROACHES.md` | What failed before the revival and why |
| `docs/MOGLOSS_NAME_PILOT.md` | Separate MoGloss/How2Sign name-selection research note |

The removed legacy scripts are in git history, not in the active tree.

## What we learned from the failed approaches

Two supervised approaches were tried before the revival: mean-pooled CLIP frame
features → T5, and MediaPipe + CLIP → a gloss-recognizer Transformer. Both
produced fluent-looking output that ignored the input. The evidence:

- zeroing the visual features left BLEU/WER unchanged;
- cross-attention entropy ratio was 0.984 (1.0 = uniform attention, encoder
  ignored);
- mean-pooled CLIP features retrieved the paired sentence at chance level.

All reported numbers from those runs are **historical and not reproducible**:
the data and checkpoints were not retained, and no held-out test split was
ever evaluated. The detailed post-mortem is in
[docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md).

## Datasets and attribution

The code is MIT-licensed; datasets are not covered by that license and are not
redistributed here.

- **How2Sign** — CC BY-NC 4.0, research use only; used by the current official-split
  baseline and the separate MoGloss pilot.
- **YouTube-ASL** — Google Research, CC BY 4.0. The repo ships the official
  video-ID list; videos are downloaded with `yt-dlp` and stay subject to
  YouTube's terms.
- **ASL Citizen** — community-sourced isolated-sign dataset, research terms;
  used only in pre-revival experiments. No ASL Citizen files or derived tables
  remain in this repository.

See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution, dataset terms, and
acquisition instructions. No videos, pose files, H5 files, or checkpoints are
included.

## Roadmap

[ROADMAP.md](ROADMAP.md) is the source of truth. The near-term order is:
validate the now-supported pretrained-encoder initialization in a real run,
produce a real landmark → text checkpoint, trim the 1,629-dim input to the 426
real coordinates, then publish a small reproducible benchmark.

## Contributing

Contributions are welcome, especially from Deaf and hard-of-hearing
contributors and sign-language researchers. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests, and where to start.

## License

MIT, Copyright © 2026 Silas Santana. See [LICENSE](LICENSE) and
[THIRD_PARTY.md](THIRD_PARTY.md).
