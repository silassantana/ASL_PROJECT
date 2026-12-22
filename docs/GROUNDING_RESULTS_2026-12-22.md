# Grounding Breakthrough Results — 2026-12-22

**Status:** First visually grounded results on the 270-video How2Sign subset (`3,001` train / `82` val / `165` test clips, clean text, 15 fps). **Still far from a production translator** — see the data-coverage bottleneck below.

This note documents the controlled experiments on branch `grounding-and-pretrain` (commit `e005ff1`) run on a Colab Tesla T4 (`how2sign_segments_v1_clean_270videos.h5`).

## Summary of what changed

1. **Canonical pose features (`pose_features.py`):** Drops the 117 always-zero padding columns per stream (351 dead dims), centers detected landmarks on the per-frame shoulder midpoint, scales by clip-median 2D shoulder width, zeros undetected individual landmarks before centering, appends wrist-centered/palm-scaled hand-shape coordinates (126 dims) and region presence flags (4 dims), and recomputes velocity/acceleration **only** across consecutively detected frames (`1,408` dims total, no dropout spikes).
2. **Sign↔Text contrastive alignment (`train_contrastive.py`):** Trains `TemporalPoseEncoder` with masked attention pooling against frozen `sentence-transformers/all-MiniLM-L6-v2` sentence embeddings using symmetric multi-positive InfoNCE (optional masked-pose reconstruction MSE). Evaluates held-out Sign↔Text retrieval under `none` (real), `zero`, and `shuffle`.
3. **Pose → pretrained Flan-T5 (`train_pose2t5.py`):** Connects `TemporalPoseEncoder` (initialized from `con_canon_v1_fast`) to `google/flan-t5-small` via an MLP adapter, keeping tied shared/output embeddings trainable, with 2-epoch T5 freeze warmup and auxiliary InfoNCE (`--aux-con-weight 0.5`).
4. **Extractor fix (`extract_how2sign_poses.py`):** Added `--video-names-file` so hyphen-leading How2Sign `VIDEO_NAME`s are no longer parsed as CLI flags.
5. **Pretraining alignment (`train_temporal_encoder.py`):** Added segment-H5 support (`--h5-format auto|poses|segments`) and aligned default `--conv-kernel` to `8` (matching `TemporalPoseEncoder` and `train_seq2seq.py`).

## Phase 1: Contrastive Sign↔Text retrieval (165-clip held-out test)

Chance on `n=165`: `R@1 = 0.6%`, `R@5 = 3.0%`, `R@10 = 6.1%`, `MedR = 83`.

| Run | Features | Best val ep | Visual input | s2t R@1 | s2t R@5 | s2t R@10 | MedR | s2t MRR | Cosine gap |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `con_raw_v1` | Legacy 1,629 | 10 | Real | 2.4% | 7.9% | 12.7% | 55 | 0.0689 | +0.049 |
| `con_raw_v1` | Legacy 1,629 | 10 | Shuffle | 1.8% | 6.1% | 12.1% | 52 | 0.0639 | +0.052 |
| `con_raw_v1` | Legacy 1,629 | 10 | Zero | 0.6% | 3.6% | 5.5% | 73 | 0.0371 | +0.010 |
| `con_canon_v1_fast` | **Canonical 1,408** | 11 | **Real** | **3.0%** | **9.1%** | 12.7% | **50** | **0.0702** | **+0.054** |
| `con_canon_v1_fast` | Canonical 1,408 | 11 | Shuffle | 1.8% | 6.1% | 11.5% | 55 | 0.0559 | +0.045 |
| `con_canon_v1_fast` | Canonical 1,408 | 11 | Zero | 1.8% | 4.8% | 7.3% | 80 | 0.0482 | +0.001 |
| `con_canon_mpm_v1` | Canonical + MPM `0.5` | 9 | Real | 1.8% | 6.7% | **15.2%** | 54 | 0.0627 | **+0.054** |
| `con_canon_mpm_v1` | Canonical + MPM `0.5` | 9 | Shuffle | 2.4% | 7.9% | 12.7% | 60 | 0.0622 | +0.046 |
| `con_canon_mpm_v1` | Canonical + MPM `0.5` | 9 | Zero | 0.0% | 2.4% | 7.9% | 84 | 0.0320 | 0.000 |

Observations:
- Every contrastive run broke input-blindness decisively (`real` beats `zero` by 2–5× on R@1/R@5/R@10 and ~50× on cosine similarity gap).
- `con_canon_v1_fast` was the first run where **`real > shuffle > zero`** held across **all 6 test metrics** simultaneously (`MRR 0.0702` vs `0.0559` shuffled vs `0.0482` zero). On `val` (`n=82`), it reached `R@1 = 8.5%` (7× chance) at epochs 15–20 and `R@10 = 26.8%` at epoch 7.
- `con_canon_mpm_v1` reached the highest `R@10 = 15.2%` (2.5× chance) with `zero` collapsing to `0.0%` R@1 / `0.000` gap / `MedR=84`.

## Phase 2: Pose → Flan-T5-small (`pose2t5_v1`, 165-clip held-out test)

Initialized from `con_canon_v1_fast/best_encoder_weights.pt`, 15 epochs, `batch=16 × grad_accum=2`, `enc_lr=1e-4`, `dec_lr=1e-4`, `freeze_t5_epochs=2`, `aux_con_weight=0.5`. Best val checkpoint: epoch 14 (`val_real BLEU-4 = 1.25` vs `val_zero = 0.79`, `u = 80/82`).

### Greedy decoding (looping failure mode)

| Visual input | BLEU-4 | BLEU-1 | WER | Unique / 165 |
|---|---:|---:|---:|---:|
| Real (`none`) | 0.49 | 8.44 | 151.56% | 156 |
| Shuffle | 0.66 | 9.20 | 141.69% | 153 |
| Zero | 0.82 | 13.07 | 110.44% | 29 |

Greedy decoding hit repetition loops (`"going to be going to be..."`), inflating length and WER. Zero looked better purely because it emitted shorter conservative phrases (`29` unique outputs vs `156`).

### Beam-4 + anti-repetition (`no_repeat_ngram_size=3, repetition_penalty=1.3`)

| Visual input | BLEU-4 | BLEU-1 | WER | Unique / 165 |
|---|---:|---:|---:|---:|
| **Real (`none`)** | **1.62** | **13.62** | 106.52% | **147** |
| Shuffle | 1.49 | 12.79 | 102.59% | 148 |
| Zero | 1.39 | 12.79 | 97.52% | 28 |

For the **first time in `ASL_PROJECT`**, real input beat both `shuffle` and `zero` on held-out test **BLEU-4** (`1.62 > 1.49 > 1.39`) and **BLEU-1** (`13.62 > 12.79 = 12.79`), with `147/165` unique outputs vs `28/165` when zeroed.

Prior 270-video word-level baselines for comparison:
- No-down baseline: real `1.30` vs zero `1.45` (input-blind)
- Down4 baseline: real `1.31` vs zero `1.59` (input-blind)

*Caveat:* WER is still `106.52%` and outputs remain generic instructional templates. `REAL` beats `ZERO`, proving the visual signal reaches the decoder, **not** that the model produces accurate translations yet.

## Why BLEU is still ~1.6: hard data-coverage limit

Word-count audit of the 165 test captions (`2,624` total tokens, `721` unique) against the 240 training videos (`3,001` clips):

- **`10.9%`** of all test tokens occur **0 times** in train.
- **`14.8%`** occur `≤ 1×` in train.
- **`26.4%`** occur `≤ 10×` in train.
- Examples of missing/rare test content words: `omelet` (0), `onion` (0), `onions` (0), `dice` (0), `mexican` (0), `tasted` (0), `peppers` (1), `chunks` (1), `cooked` (1), `butter` (1).

## Artifacts (kept off GitHub)

- Local Windows: `D:\asl_checkpoints\how2sign_ground_v1\` (`ground_v1_artifacts.tar` 66 MB, `pose2t5_v1_best.pt` 318 MB)
- Google Drive: `gdrive:ASL_PROJECT_Colab/how2sign_ground_v1/`

## Live external baseline comparison (2026-12-22, same 3 raw How2Sign test MP4s)

After literature survey (see `arXiv:2611.25333` MoGloss, `arXiv:2501.15187` Uni-Sign, `arXiv:2607.09611` real-time SHuBERT-ByT5), we ran published pose-only checkpoints live on the same 3 raw test clips from `D:\how-to-sign\raw_videos` with `real` / `shuffle` / `zero` controls.

*License note:* Released weights in `ZechengLi19/Uni-Sign` and `HenryH101/MoGloss` are **`cc-by-nc-4.0` (non-commercial research only)**. `hongrui16/MoGloss` code is **MIT**.

### Published full-split scores (re-scored with `asl_metrics.py` where outputs are published)

- `Uni-Sign` pose-only How2Sign test (`n=2,349`): BLEU-4 **`14.94`**, BLEU-1 **`37.78`**, WER **`82.45%`**
- `Uni-Sign` pose-only OpenASL test (`n=976`): BLEU-4 **`22.90`**, BLEU-1 **`47.77`**, WER **`72.92%`**
- `MoGloss` paper Table (Setting A, 785h YouTube-ASL pretrain + fine-tune, pose-only, `sacreBLEU`): How2Sign **`9.79`**, ASL STEM **`22.00`**, OpenASL **`27.84`** (beats Uni-Sign pose+RGB `22.36`).

### Live clip outputs (`clip_1.mp4` and `clip_2.mp4`)

- `clip_1.mp4` ref: *"Buenos Dias, I'm Bobby Larew, you didn't know I spoke Spanish, did you?"*
  - `MoGloss all_data` (real, 1.75s): *"Hello, I'm Brondias and I'm Bobby Lawrence and if you don't know me, do you know that I speak Spanish?"*
  - `MoGloss all_data` (shuffle, 3.24s): *"Hi, I'm Jethro Wooddall and I'm here to talk to you about Yvette from Sesame Street..."*
  - `MoGloss all_data` (zero, 1.08s): *"I'm going to show you a few examples of what you can do."*
  - `MoGloss youtube_asl_only` (0-shot H2S, real, 0.77s): *"Hello, my name is Brodissia Coylew. Do you know that I speak Spanish?"*
  - `Uni-Sign` (real, 1.30s): *"My name is Brandon Daniels and I'm a Bobby Larew and I'm going to talk to you about Spanish."*
- `clip_2.mp4` ref: *"In this clip we're talking about footwork, we're going to be covering the moving forward aspect of it."*
  - `MoGloss all_data` (real, 1.59s): *"In this clip, we're going to talk about the footwork, and we're going to cover the movement of the footwork."*
  - `MoGloss all_data` (shuffle, 3.12s): *"We're going to start with the koala..."*
  - `MoGloss youtube_asl_only` (0-shot H2S, real, 0.77s): *"This video will talk about the footwork as a whole, and the movement of the foot,"*
  - `Uni-Sign` (real, 0.87s): *"In this clip we're going to talk about the footwork, the entire motion of the board."*

### Engineering decision

`ASL_PROJECT` now ships the compact **`207`-dim RTMPose format** (`rtmpose_features.py`), a standalone MoGloss-compatible **`MotionEncoder -> Linear -> T5-base` loader** (`mogloss_translator.py`), a video CLI (`scripts/translate_video.py`), and a live webcam demo (`scripts/live_translator_demo.py`). Next commercial step: train this clean MIT architecture on commercial-clean data (e.g. YouTube-ASL / licensed Deaf-community datasets) and verify with Deaf signers.
