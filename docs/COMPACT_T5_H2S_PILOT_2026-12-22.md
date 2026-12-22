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
  0.1, grad clip 1.0, batch 16 × grad accumulation 8 (effective 128), 20 epochs.
- T4 timing: ~1.6 s/optimizer step; first epoch (including 250-span val) 437.8s.
- First validation (epoch 1, greedy): **BLEU-4 0.15**, BLEU-1 4.58, WER 199.1%,
  n=250. Training loss was still falling (14.46 → ~6.66 within epoch 1); this is
  an early, undertrained reading, not a conclusion.
- Run: `/content/compact_h2s_run` (latest.pt, best.pt, metrics.json);
  log `/content/compact_h2s_train.log`; scripts
  `/content/train_compact_t5.py`, `/content/eval_compact_t5.py`.

## Next

1. Let the 20-epoch H2S-only run finish; evaluate the best val checkpoint on
   all 2,342 official test clips (beam 5, max_new_tokens 128).
2. Record both val and test; compare with the compact-paper H2S-only number and
   the MoGloss T5-base baseline (11.16 B4).
3. If it is as weak as the paper suggests, the next experiment is a compact
   student trained on YouTube-ASL + How2Sign (or distilled from MoGloss teacher
   outputs). That is a multi-hour, larger-data step; H2S-only is the control.
