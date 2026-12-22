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

`ASL_PROJECT` now ships the compact **`207`-dim RTMPose format** (`rtmpose_features.py`), a standalone MoGloss-compatible **`MotionEncoder -> Linear -> T5-base` loader** (`mogloss_translator.py`), a video CLI (`scripts/translate_video.py`), a chunked long-video CLI (`scripts/translate_long_video.py`), a subtitle evaluation harness (`scripts/eval_video_vs_subtitles.py`, commit `ca1952b`), and a live webcam demo (`scripts/live_translator_demo.py`). Next commercial step: train this clean MIT architecture on commercial-clean data (e.g. YouTube-ASL / licensed Deaf-community datasets) and verify with Deaf signers.

## In-the-wild video vs. subtitle benchmark (`S5sr1RY-uoo`, 23.4 min)

First real full-length evaluation against held-out English subtitles (`csk.en.vtt`, YouTube auto-captions of the interpreter voiceover: `444` raw cues → `162` merged spans after rolling WebVTT deduplication). All predictions come strictly from **2D RTMPose keypoints** (`christine_sun_kim_rtm_full.npz`, ~12 fps) fed into `HenryH101/MoGloss` **`all_data.pt`** (`cc-by-nc-4.0`, research only) — zero audio or subtitle input. Run on Colab T4 (`ca1952b`, cost `0.29` compute units; `195.73` remaining).

| Run | Mode | Spans (used/total) | Filter | BLEU-4 | BLEU-1 | WER | Tok-F1 | LenR | Uniq | Unmatched | Stream WER | Stream B4 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `pred_all` (blind 10 s `smart_segment`) | `none` | `162/162` | none | 3.62 | 14.42 | 104.2% | 17.2% | 0.68 | 129 | 3 (17w) | 85.7% | 8.02 |
| `pred_025` (blind 10 s `smart_segment`) | `none` | `156/162` | `min_hand_frac=0.25` | 3.83 | 15.28 | 104.4% | 17.9% | 0.71 | — | 4 (20w) | 85.6% | 8.35 |
| **`oracle_025`** (caption boundaries) | **`none`** | **`156/162`** | `min_hand_frac=0.25` | **4.39** | **18.55** | **99.1%** | **21.8%** | **0.80** | **156** | 0 (0w) | 87.0% | **9.34** |
| `oracle_025` (caption boundaries) | `shuffle` | `156/162` | `min_hand_frac=0.25` | 0.47 | 13.02 | 146.6% | 16.2% | 1.50 | 156 | 0 (0w) | 135.7% | 4.76 |
| `oracle_025` (caption boundaries) | `zero` | `156/162` | `min_hand_frac=0.25` | 0.37 | 11.37 | 108.3% | 12.1% | 0.87 | **13** | 0 (0w) | 92.9% | 0.74 |
| `oracle_all` (caption boundaries) | `none` | `162/162` | `min_hand_frac=0.00` | 4.26 | 18.37 | 99.1% | 21.6% | 0.81 | 162 | 0 (0w) | 87.1% | 9.34 |

Key findings:
- **Strong visual grounding on real long-form video (`156/162` spans):** `none` beats `zero` by **`11.9×`** on per-span BLEU-4 (`4.39` vs `0.37`) and **`12.6×`** on boundary-independent Stream B4 (`9.34` vs `0.74`), with `156/156` unique predictions vs **`13/156`** mode collapse when blanked. `none` beats `shuffle` by **`9.3×`** on BLEU-4 (`4.39` vs `0.47`) and **47.5 pts** lower WER (`99.1%` vs `146.6%`).
- **Segmentation vs model error:** Moving from blind 10 s `smart_segment` cuts (`pred_025`) to exact caption boundaries (`oracle_025`) gained `+0.56` BLEU-4 (`3.83 → 4.39`) and `+0.99` Stream B4 (`8.35 → 9.34`). Most remaining error comes from **domain shift / fingerspelling / caption lag / sparse non-signing segments** (e.g. `[20:03–20:30]` spans 27 s of gallery walk with ref `"floor."`, triggering storybook hallucinations like `"Mr. Wonka"` and `"the little old lady"`).
- **Stream vs per-span alignment:** On blind `smart_segment` outputs, per-span `B4=3.62 / WER=104.2%` severely understated continuity compared to full-timeline `Stream B4=8.02 / Stream WER=85.7%` because 10 s cuts straddled caption boundaries.

Representative `oracle_025` examples:
- `[00:08–00:15]` REF: *"The word echo I think in English is a beautiful"*
  - `none`: *"The word 'echo' I heard in English is a beautiful word."*
  - `shuffle`: *"We have a pedagogical e-book with English words in English, Spanish, and Portuguese..."*
  - `zero`: *"I'm going to show you a few examples of what you can do."*
- `[00:57–01:06]` REF: *"The title of my show is All Day All Night. And this idea of all day all"*
  - `none`: *"The theme is 'All Day, All Night.'"*
  - `shuffle`: *"He won the gold medal and went on to play in the NBA, the Philadelphia Eagles..."*
  - `zero`: *"I'm going to show you a few examples of what you can do."*
- `[15:21–15:30]` REF: *"community and because of our limited access to education that means that there are not that many job"*
  - `none`: *"Because of our limited access to education, there aren't many professional opportunities."*
  - `shuffle`: *"What does it mean to be a teacher or a family member?..."*
  - `zero`: *"I'm going to show you a few examples of what you can do."*

Artifacts (kept off GitHub):
- Windows: `D:\asl_data\samples\eval_csk_ablation\` (`pred_025`, `oracle_025`, `oracle_all`), `D:\asl_data\samples\csk.en.vtt`, `D:\asl_data\samples\csk_ablation_results.tar`
- `arch-lan`: `/home/silass/asl_data/samples/csk_ablation_results.tar`, `/home/silass/asl_data/samples/csk.en.vtt`
- Google Drive: `gdrive:ASL_PROJECT_Colab/samples/` (`csk_ablation_results.tar`, `christine_sun_kim_rtm_full.npz`, `csk.en.vtt`, `christine_sun_kim_full.srt`)

## Held-out How2Sign `val` 5-video benchmark (`n = 63`, human captions)

Ran `eval_video_vs_subtitles.py --manifest` on 5 diverse raw How2Sign `val` videos from `D:\how-to-sign\raw_videos` (downscaled to `640×360 @ 12 fps`, `42.7 MB` total) with `HenryH101/MoGloss` **`all_data.pt`** (`cc-by-nc-4.0`, research only) and `min_hand_frac=0.0` on Colab T4 (`0.39` compute units; `195.34` remaining).

- **Leakage check (verified directly on `HenryH101/MoGloss`):** All 5 video IDs returned `False` (case-insensitive) in `splits/setting_b/train.txt`, `val.txt`, `joint_train.txt`, `translation_train.txt` (`470,238` lines), and `val_600.txt`.
- **Evaluator fix included with this run:** Multi-video `corpus.stream` previously sorted predictions across all videos by timestamp while keeping references in manifest order, inflating `none` stream WER from `72.3%` to `90.6%`. Fixed via per-video `_aggregate_corpus_metrics()` (unit-tested in `tests/test_eval_subtitles.py`), and `Bottom` misses no longer overlap `Top 5` on short videos.

### Corpus-wide aggregate (`n = 63` human-written sentences, `1,211` ref words)

| Ablation | BLEU-4 | BLEU-1 | WER | Tok-F1 | LenR | Uniq | Stream WER | Stream B4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none` (real)** | **`17.75`** | **`46.14`** | **`74.7%`** | **`45.3%`** | **`0.97`** | **`63`** | **`72.3%`** | **`19.60`** |
| `shuffle` | `1.98` | `17.82` | `149.8%` | `24.3%` | `1.61` | `63` | `143.3%` | `4.30` |
| `zero` | `0.86` | `15.59` | `99.3%` | `14.3%` | `0.84` | **`15`** | `91.5%` | `1.07` |

### Per-video breakdown (`none` vs `shuffle` / `zero`)

| Video | Topic | Clips | Real B4 | Shuf B4 | Zero B4 | Real WER | Real Tok-F1 | Real Stream B4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `DwlVtUKfv3s-5-rgb_front` | Tennis | `7/7` | **`29.47`** | `1.44` | `1.40` | **`53.3%`** | **`63.4%`** | **`30.48`** |
| `Eh2AVkAQsxI-5-rgb_front` | Hair highlights | `19/19` | **`21.99`** | `1.76` | `1.25` | **`68.2%`** | `42.4%` | **`23.73`** |
| `bb1Z5dw4N-s-8-rgb_front` | Public speaking | `12/12` | **`12.45`** | `4.12` | `1.76` | `80.2%` | `48.1%` | `15.94` |
| `bUFsn9GQsCg-8-rgb_front` | LAPD feral cats | `15/15` | **`9.42`** | `0.65` | `0.63` | `82.0%` | `42.4%` | `9.74` |
| `_7uBzSGPQis-5-rgb_front` | Posture / yoga | `10/10` | **`6.17`** | `0.72` | `0.50` | `94.6%` | `39.3%` | `7.04` |

Comparison with out-of-domain `S5sr1RY-uoo` (`BLEU-4=4.39`, `WER=99.1%`, `Stream B4=9.34`): clean studio framing, human-aligned timestamps, and matching instructional domain jump BLEU-4 **4×** (`4.39 → 17.75`, `real` beats `zero` by **`20.6×`** and `shuffle` by **`9.0×`**) and cut WER by **24.4 pts** (`99.1% → 74.7%`).

Artifacts (kept off GitHub):
- Windows: `D:\asl_data\samples\h2s_val_5\eval_out\` (`report.md`, `summary.json`), `h2s_val_results.tar`
- `arch-lan`: `/home/silass/asl_data/samples/h2s_val_results.tar`
- Google Drive: `gdrive:ASL_PROJECT_Colab/samples/h2s_val_5/h2s_val_results.tar`

## Full official How2Sign `test` split (`n = 2,342`, `all_data.pt`)

Evaluated `HenryH101/MoGloss` **`all_data.pt`** (`cc-by-nc-4.0`, Setting B, research only) on all **`2,342 / 2,342`** official test clips from `splits/setting_b/test_how2sign.txt` using MoGloss's pre-extracted RTMPose 2D keypoint shards (`keypoints/rtmpose_2d/how2sign/how2sign-0000{0..4}.tar`, converted via `rtmpose_features.frame_features`). Batched beam-4 (`max_new_tokens=64`, no repetition penalty, `bfloat16` autocast) on Colab T4 (`938.8 s`, cost **`0.41`** compute units; **`194.93`** remaining).

- **Leakage self-audit:** **`0/2,342`** overlap against `splits/setting_b/train.txt`, `joint_train.txt`, `translation_train.txt`, and `val_600.txt`.

| Ablation | n | Norm BLEU-4 | Norm BLEU-1 | WER | SacreBLEU-13a B4 | SacreBLEU-13a B1 | LenR | Unique | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`none` (real)** | **`2,342`** | **`11.16`** | **`30.40`** | **`96.64%`** | **`10.38`** | **`32.67`** | **`1.04`** | **`2,254`** | 302 s |
| `shuffle` | `2,342` | 1.11 | 8.11 | 159.81% | 1.04 | 9.87 | 1.62 | 2,229 | 351 s |
| `zero` | `2,342` | 0.90 | 12.66 | 100.72% | 0.89 | 16.55 | 0.79 | **24** | 197 s |

### Per-video BLEU-4 distribution (`138` test videos with `n ≥ 5` clips)

- Min: **`0.25`** (`g0yUlOaqL6k`, `n=16` — terrarium maintenance; misses rare terms and hallucinates *"travel bag, a dunk and a tie"*, *"water resistant batteries"*)
- P25: **`3.79`** (`g1z6HOJ0yRw`, `n=13`)
- Median: **`7.52`** (`Fzj3jz2Imf0`, `n=6`)
- P75: **`14.17`** (`fzXsxNFczRA`, `n=5`)
- Max: **`53.95`** (`fzNnTgHa1lM`, `n=6` — violin double-stops; *"working in the third we're going to G and D and again, you'll see here that your first chord is really acting as an anchor..."*)

Key takeaways:
- **External-checkpoint evaluations are now frozen** after this run; treat these numbers strictly as reference baselines, not as our own trained model or a SOTA claim.
- Our standalone MIT `MoGlossTranslator` loader ran Setting B `all_data.pt` at `sacreBLEU-13a = 10.38` (same ballpark as MoGloss's published Setting A `9.79`, though **not** an apples-to-apples reproduction because the settings differ). On the same normalized `asl_metrics.py` scale, this `11.16` trails the re-scored `Uni-Sign` pose-only How2Sign test score (`14.94`).
- Strong temporal grounding holds across the full official split: `none` beats `shuffle` by **`10.1×`** (`11.16` vs `1.11`) and `zero` by **`12.4×`** (`11.16` vs `0.90`), with **`2,254/2,342`** (`96.2%`) unique outputs vs **`24/2,342`** (`1.0%`) mode collapse when blanked.
- **Scope caveats:** This run used MoGloss's pre-extracted RTMPose keypoints (testing the decoder on fixed features, not our own extractor end-to-end) and audited **video-ID** overlap only — not **signer** overlap across splits.
- **Reality check:** The earlier 5-video `val` sample (`17.75`) sat above **P75** of the full test distribution (`median = 7.52`), and overall `WER = 96.64%` confirms **general reliability is still far from production** — especially on rare/domain-specific vocabulary.

Next step: commercial-clean data/provenance audit and locked signer-disjoint split before writing new training code — see [COMMERCIAL_DATA_AUDIT.md](COMMERCIAL_DATA_AUDIT.md).

Artifacts (kept off GitHub):
- Windows: `D:\asl_data\samples\h2s_test_full\eval_out\` (`report.md`, `summary.json`, `predictions_{none,zero,shuffle}.jsonl`), `h2s_test_full_results.tar`
- `arch-lan`: `/home/silass/asl_data/samples/h2s_test_full_results.tar`
- Google Drive: `gdrive:ASL_PROJECT_Colab/samples/h2s_test_full/h2s_test_full_results.tar`
