# Slice 2: compact T5-small How2Sign pilot — 2026-12-22 (in progress)

**Goal:** build a 77M-parameter, CPU-friendlier student for the free community
translator. This note records the first controlled baseline, not a final result.

## Why H2S-only is a baseline, not the target

The compact reference (Chen & Tsai, *Towards Compact Sign Language Translation:
Frame Rate and Model Size Trade-offs*, arXiv:2605.09554) uses a single linear
projection into T5-small and reports **9.53 BLEU-4 at 12 fps** after training on
How2Sign **plus YouTube-ASL (610k captions)**. The same paper's **How2Sign-only**
T5-small result is **0.82 BLEU-4** at 12 fps (24 fps: 10.06 vs 9.53). We are
therefore treating H2S-only as a controlled baseline first; a competitive
CPU student likely needs YouTube-ASL and/or teacher distillation from MoGloss.

*https://arxiv.org/abs/2605.09554 — external reference, CC BY-NC 4.0 (paper).*

## Data and split hygiene

- Download: `HenryH101/MoGloss` `keypoints/rtmpose_2d/how2sign/how2sign-0000{0..4}.tar`
  (4.62 GB) + metadata/splits (CC BY-NC 4.0, research-only).
- Built `/content/h2s_compact_256.h5` (1.1 GB) from **33,386** clips with
  `rtmpose_features.frame_features`: 207-d features, capped at 256 frames,
  float16, train/val/test groups, captions and IDs.
- **Split issue found:** all **250** `h2s__` IDs in `splits/setting_b/val.txt`
  are also listed in `splits/setting_a/finetune_how2sign_train.txt`. They must
  not be used as validation while training on the latter. The H5 train group
  therefore has **30,794** valid training clips (31,044 minus those 250); val
  is 250; test is 2,342. Train/test overlap: 0; val/test overlap: 0.
- Our separate 5-video confidence-validation set is **not** in the 250-clip
  `setting_b` val set (all five video IDs absent), so its "held-out" status is
  unaffected.
- Expected first-pass caveat: this H2S-only student sees 30.8k clips, not the
  610k mixed corpus.

## Model and training

- `CompactPoseT5`: **77,067,648 parameters**. A single `Linear(207 → 512)` plus
  dropout feeds pretrained `google/t5-v1_1-small`; no temporal encoder.
  Input features are standardized with train-set mean/std (stored in H5).
- AdamW lr 3e-4, 500-step warmup + cosine, weight decay 0.01, label smoothing
  0.1, grad clip 1.0, batch 16 × grad accumulation 8 (effective 128); planned
  20 epochs but **stopped after epoch 8** to move the T4 to teacher inference.
- T4 timing: ~1.6 s/optimizer step; first epoch (including 250-span val) 437.8s.
- Validation (250 spans, greedy, n=250): epoch 1 B4 0.149, epoch 2 0.069,
  epoch 3 0.189, epoch 4 0.589, epoch 5 0.932, epoch 6 0.472, epoch 7 **1.269**
  (best; B1 10.85, WER 110.8%), epoch 8 0.833. The curve is noisy but has
  already passed the compact paper's H2S-only 0.82; further H2S-only epochs
  look like a poor use of the T4 compared with the distillation pilot.
- **No full-test evaluation yet** for this student. Best checkpoint:
  `/content/compact_h2s_run/best.pt` (epoch 7, 295 MB). Run logs/metrics at
  `/content/compact_h2s_train.log` and `/content/compact_h2s_run/metrics.json`.
- Run: `/content/compact_h2s_run` (latest.pt, best.pt, metrics.json);
  log `/content/compact_h2s_train.log`; scripts
  `/content/train_compact_t5.py`, `/content/eval_compact_t5.py`.

## YouTube-ASL distillation pilot (started)

- Source: MoGloss `keypoints/rtmpose_2d/youtube_asl/` (19 shards, 18.54 GB) plus
  `metadata/youtube_asl.jsonl` (232,129 rows) and `splits/setting_b/*`.
  `setting_b/train.txt` has **228,399** `yt__` IDs; `val.txt` **572**;
  `test_youtube_asl.txt` **3,158**. Train/val/test overlap = 0.
- Pilot sample (seed 42): **20,000 train clips from 5,938 videos** + **572 val**.
  Manifest: `D:\asl_data\distill_yt_pilot\pilot20k_manifest.jsonl`.
- H5: `/content/distill_yt_pilot/yt_pilot20k_256.h5` (858 MB; 20,572 clips;
  207-d features, 256-frame cap; train/val/human captions; ID→string mapping).
  Val keys were remapped from global indices 20000–20571 to 0–571 and verified
  (`val 572/572`, `train 20000/20000`).
- Teacher: MoGloss `all_data.pt` (CC-BY-NC-4.0) on the T4, beam 4, max_new 64,
  no_repeat_ngram 3, repetition penalty 1.2, outputs + `mean_token_prob` +
  quote/story flags. Smoke test: 40 rows in 12 s, clean outputs; full run started
  on all 20,572 clips and finished (~40 min; 20,000 train after a resume-bug fix
  skipped the already-done train rows, then 572 val).
- Teacher output quality against source YouTube-ASL captions (normalized):
  **train B4 34.20 / B1 52.90 / WER 60.5%** (20,000 rows; mean p 0.682;
  18,982 unique; 1,644 quote artifacts; 54 known story leaks); **val B4 19.00 /
  B1 41.25 / WER 79.5%** (572 rows; mean p 0.634; 572 unique; 39 quote
  artifacts; 0 story leaks). Quote artifacts are cleaned in the `text` field
  used as labels. The teacher was trained on YouTube-ASL, so these are
  in-domain teacher-vs-captions numbers, not student results.
- Teacher JSONL: `D:\asl_data\distill_yt_pilot\teacher_pilot20k.jsonl` (local,
  also backed up to `gdrive:ASL_PROJECT_Colab/distill_yt_pilot/`).
- Completed an 8-epoch compact student on the teacher labels (`train_compact_yt.py
  --targets teacher`, 20k train / 572 held-out val). Val BLEU-4 by epoch:
  **0.013, 0.121, 0.037, 0.063, 0.019, 0.095, 0.073, 0.075**; best is epoch 2
  (B1 3.86, WER 103.4%). The run did not show a useful upward trend at this
  scale. This is a negative pilot result, not a reason to keep spending T4
  hours blindly.
- T4 was stopped after the run; artifacts backed up at
  `D:\asl_data\distill_yt_pilot\backup\` (H5s, H2S/teacher-student best
  checkpoints, logs, metrics). Google Drive has the YT pilot H5 and teacher
  JSONL at `gdrive:ASL_PROJECT_Colab/distill_yt_pilot/`.
- Next: run the matched human-caption YT control to separate "teacher labels
  are hard" from "20k/8 epochs is too little", and evaluate the H2S-only best
  checkpoint on the full 2,342 test. Do not launch a longer training run until
  that control is checked.

## Follow-up checks (2026-12-22, Colab T4 `compact_checks`)

### Check 1 — H2S-only student on full official How2Sign `test` (`2,342` clips)

Evaluated `h2s_compact_best.pt` (epoch 7) with `beams=4`, seed `42`, and
per-clip raw 207-d feature ablations (`none`, `shuffle`, `zero`) applied before
standardization (matching MoGloss ablation semantics):

| Ablation | n | Norm BLEU-4 | Norm BLEU-1 | WER | SacreBLEU-13a B4 | LenR | Unique | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none` (real)** | 2,342 | 0.78 | 6.11 | 98.02% | 0.80 | 0.48 | **13** | 148.2 s |
| **`shuffle`** | 2,342 | 0.78 | 6.26 | 97.75% | 0.80 | 0.48 | **11** | 104.0 s |
| **`zero`** | 2,342 | 0.00 | 0.00 | 99.03% | 0.00 | 0.06 | **1** | 26.7 s |

Findings:
- Reproduces the compact paper's H2S-only 0.82 reference (`0.80` `sacreBLEU-13a`).
- **Zero temporal sensitivity** (`none == shuffle == 0.78`) and **severe mode
  collapse** (`13/2,342` unique outputs real; `1/2,342` zeroed).
- Note: aggregate stdout metrics captured; per-clip JSON was not downloaded
  before Colab reclaimed the VM (can be regenerated later from
  `D:\asl_data\distill_yt_pilot\backup\h2s_compact_best.pt`).

### Check 2 — Human-caption YT control (partial; VM reclaimed)

Fresh `train_compact_yt.py --targets human` (`20k` clips, seed `42`, identical
8-epoch schedule to teacher run). Colab reclaimed the session after ~25 min
without a kernel heartbeat (`188.90` compute units left, `0` active sessions).
Captured epochs 1–3 only (no saved checkpoint):

| Epoch | Human `val B4` | Human `val B1` | Human `WER` | Teacher `val B4` | Teacher `val B1` | Teacher `WER` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.002 | 0.04 | 104.1% | 0.013 | 0.44 | 102.8% |
| 2 | 0.056 | 2.87 | 102.9% | **0.121** | 3.86 | 103.4% |
| 3 | **0.110** | **5.17** | **102.0%** | 0.037 | 1.25 | 98.9% |

Lesson: keep a ≤10-min `colab exec` heartbeat on long detached T4 jobs so
Colab's idle-kernel watchdog does not reclaim active GPU subprocesses.
