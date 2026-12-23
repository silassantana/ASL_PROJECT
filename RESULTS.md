# Results

> **Scope:** covers both the in-repo training experiments (How2Sign 70- and
> 270-video subsets) and the live external pose-only comparisons (`Uni-Sign`,
> `MoGloss`). Full 2026-12-22 experiment logs and raw clip transcripts are in
> [docs/GROUNDING_RESULTS_2026-12-22.md](docs/GROUNDING_RESULTS_2026-12-22.md).
> The separate MoGloss/How2Sign name-selection pilot is shelved after a null
> corrected seed-0 retrain; see [docs/MOGLOSS_NAME_PILOT.md](docs/MOGLOSS_NAME_PILOT.md).

## Current verified findings (2026-12-22)

There is **still no commercial-clean, production-ready translator trained
inside this repo**, and no public benchmark artifact checked into git (How2Sign
is CC BY-NC 4.0 research-only). However, we now have:

1. **Controlled in-repo grounding breakthrough (270 How2Sign videos: `3,001` train / `82` val / `165` test):**
   - Plain word-level seq2seq baselines were **input-blind** (`zero` beat `real`).
   - Switching to canonical `1,408`-d features (`pose_features.py`) + multi-positive
     InfoNCE (`train_contrastive.py`) + Flan-T5-small (`train_pose2t5.py`) broke
     input-blindness on **both retrieval and generation**, with `real > shuffle > zero`.
   - Data coverage caps absolute BLEU on 240 train videos: `10.9%` of test tokens
     never occur in train and `26.4%` occur `≤ 10×`.
2. **Working local research translator (`207`-d RTMPose + `MoGlossTranslator`):**
   - Third-party `HenryH101/MoGloss` weights (`cc-by-nc-4.0`, research only) run
     locally on Windows CPU and Colab T4 with strong temporal grounding
     (`real > shuffle > zero`) and sub-second GPU inference.

### In-repo How2Sign experiments (same `165`-clip held-out test set)

| Run | Best val ep | Test Real BLEU-4 | Test Shuffle | Test Zero | Notes |
|---|---:|---:|---:|---:|---|
| 70-video word baseline (`255` train) | 6 | 0.13 | — | 0.13 | Input-blind pipeline floor |
| 270-video word baseline, no down | 3 | 1.30 | 1.06 | **1.45** | Input-blind (`zero > real`) |
| 270-video word baseline, 4× down | 2 | 1.31 | 1.30 | **1.59** | Input-blind (`zero > real`) |
| **`pose2t5_v1` (canon + InfoNCE + Flan-T5-small, beam-4 anti-loop)** | **14** | **1.62** | **1.49** | **1.39** | **First grounded run (`real > shuffle > zero`); `147/165` unique vs `28` zero** |

### Contrastive Sign↔Text retrieval (`165`-clip test; chance: `R@1=0.6%`, `R@5=3.0%`, `R@10=6.1%`, `MedR=83`)

| Run | Input | s2t R@1 | s2t R@5 | s2t R@10 | MedR | MRR | Cosine gap |
|---|---|---:|---:|---:|---:|---:|---:|
| `con_raw_v1` (ep 10) | Real | 2.4% | 7.9% | 12.7% | 55 | 0.0689 | +0.049 |
| `con_raw_v1` (ep 10) | Zero | 0.6% | 3.6% | 5.5% | 73 | 0.0371 | +0.010 |
| `con_canon_v1_fast` (ep 11) | **Real** | **3.0%** | **9.1%** | 12.7% | **50** | **0.0702** | **+0.054** |
| `con_canon_v1_fast` (ep 11) | Shuffle | 1.8% | 6.1% | 11.5% | 55 | 0.0559 | +0.045 |
| `con_canon_v1_fast` (ep 11) | Zero | 1.8% | 4.8% | 7.3% | 80 | 0.0482 | +0.001 |
| `con_canon_mpm_v1` (ep 9) | Real | 1.8% | 6.7% | **15.2%** | 54 | 0.0627 | **+0.054** |
| `con_canon_mpm_v1` (ep 9) | Zero | 0.0% | 2.4% | 7.9% | 84 | 0.0320 | 0.000 |

### Controls establishing architecture capability

- **32-clip overfit control:** Real BLEU-4 `100.00` (WER `0.00%`) vs zero `13.00` (WER `94.87%`). Single-clip shuffle kept `98.57` (shortcut-vulnerable because it preserves the frame-vector multiset; do not use as a temporal gate).
- **Order-swap control (`[A,B]→capA capB` vs `[B,A]→capB capA`):** Real exact normalized order accuracy **`32/32`** vs shuffle `18/32` vs zero `6/32`, proving `TemporalPoseEncoder` + decoder can represent temporal order.

### External pose-only reference scores (`cc-by-nc-4.0`, research only)

- **`Uni-Sign` pose-only** (re-scored with `asl_metrics.py` from published outputs):
  - How2Sign test (`n=2,349`): **BLEU-4 `14.94`**, BLEU-1 `37.78`, WER `82.45%`
  - OpenASL test (`n=976`): **BLEU-4 `22.90`**, BLEU-1 `47.77`, WER `72.92%`
- **`MoGloss` (`arXiv:2611.25333`, paper Table, Setting A, `sacreBLEU`, pose-only):**
  - How2Sign **`9.79`**, ASL STEM **`22.00`**, OpenASL **`27.84`** (beats Uni-Sign pose+RGB `22.36`).
- Live side-by-side tests on 3 raw How2Sign test MP4s confirmed strong `real > shuffle > zero` grounding.
- **First full-length in-the-wild subtitle benchmark (`S5sr1RY-uoo`, 23.4 min, `all_data.pt`, `csk.en.vtt` auto-captions, `156/162` spans at `min_hand_frac=0.25`):**
  - `oracle_025` **`none`**: BLEU-4 **`4.39`**, BLEU-1 **`18.55`**, WER **`99.1%`**, Tok-F1 **`21.8%`**, `156/156` unique, **Stream B4 `9.34`** (Stream WER `87.0%`)
  - `oracle_025` `shuffle`: BLEU-4 `0.47`, WER `146.6%`, Stream B4 `4.76`
  - `oracle_025` `zero`: BLEU-4 `0.37`, WER `108.3%`, **`13/156`** unique (mode collapse), Stream B4 `0.74`
  - `pred_025` (blind 10 s `smart_segment`): BLEU-4 `3.83`, Stream B4 `8.35` (Stream WER `85.6%`) — segmentation explains only `+0.56` B4 / `+0.99` Stream B4 of the gap; domain shift, fingerspelling, caption lag, and sparse non-signing segments dominate. See [docs/GROUNDING_RESULTS_2026-12-22.md](docs/GROUNDING_RESULTS_2026-12-22.md).
- **Held-out How2Sign `val` 5-video benchmark (`all_data.pt`, `n = 63` human-written sentences, verified absent from all `MoGloss` Setting B splits):**
  - **`none`**: BLEU-4 **`17.75`**, BLEU-1 **`46.14`**, WER **`74.7%`**, Tok-F1 **`45.3%`**, `63/63` unique, **Stream B4 `19.60`** (Stream WER **`72.3%`**)
  - `shuffle`: BLEU-4 `1.98`, WER `149.8%`, Stream B4 `4.30`
  - `zero`: BLEU-4 `0.86`, WER `99.3%`, **`15/63`** unique, Stream B4 `1.07`
  - Per-video `none` BLEU-4 spanned `6.17` (posture) to **`29.47`** (tennis, `WER 53.3%`). See [docs/GROUNDING_RESULTS_2026-12-22.md](docs/GROUNDING_RESULTS_2026-12-22.md).
- **Segmentation A/B on the 5-video val set (2026-12-23, CPU, no retraining):** same cached RTMPose features + oracle-matched decode, 63 references. Stream B4 / stream WER: fixed6 `17.23`/`96.78%`; fixed12 `18.50`/`87.04%`; fixed16 `19.45`/`84.39%`; smart10 `17.26`/`92.65%`; **smart20 `21.13`/`82.99%`**; oracle reference spans `19.72`/`72.75%`. smart20 is the best candidate vs current fixed6, but still 10.2 pts worse WER than oracle; app default not flipped yet because A/B used fp32 + oracle decode + no confidence gating. See [docs/SEGMENTATION_AB_2026-12-23.md](docs/SEGMENTATION_AB_2026-12-23.md).
- **Model-lever prechecks (2026-12-23, CPU, no retraining; arch-GPU rerun confirmed):** (1) published `finetune_how2sign.pt` improves H2S 5-val (span B4 `17.96 → 18.97` CPU, `17.96 → 18.78` GPU; stream WER `72.75% → 69.94%` CPU, `71.76% → 69.53%` GPU) but loses on CSK 156 (span B4 `4.39 → 3.59` CPU, `4.38 → 3.40` GPU; stream WER `87.00% → 96.80%` CPU, `86.75% → 96.15%` GPU) — confirm specialist forgetting, **do not adopt**. (2) On Dwl, 12 fps/720p vs 12 fps/360p is mixed/slightly worse; 24 fps/720p raises stream B4 (`30.50 → 33.18` CPU, `30.48 → 33.19` GPU) but also WER (`54.07% → 55.56%` CPU, `53.33% → 55.56%` GPU) on one clip/7 spans — **no consistent gain**. Keep `all_data.pt`; next is multi-domain LoRA. See [docs/FINETUNE_AND_INPUT_CHECKS_2026-12-23.md](docs/FINETUNE_AND_INPUT_CHECKS_2026-12-23.md).
- **Bounded multi-domain GRPO LoRA pilot (2026-12-23, 200 steps, T4+arch eval) — FAILED full-test gate:** step200 vs step0 on val: H2S 5-val B4 `17.96 → 18.36` / WER `74.48% → 73.58%`; YT-val100 B4 `18.27 → 18.54` / WER `78.57% → 78.89%`; CSK 156 B4 `4.39 → 4.47` / WER `99.31% → 99.31%`. Mean KL last50 `0.00107`; length ratios stable. Grounding on step200: H2S `18.36 / 2.12 / 0.82`, YT `18.54 / 1.96 / 0.35`, CSK `4.47 / 0.47 / 0.35` for `none / shuffle / zero`. **Full 2,342-clip H2S test: adapter 10.916 B4 / 97.39% WER vs all_data 11.156 / 96.64% — paired bootstrap ΔB4 −0.240, 95% CI [−0.444, −0.031], p(Δ>0)=0.01.** Val gains were small-sample noise; not promoted, no 600-step continuation; app default stays `all_data.pt`. See [docs/GRPO_PILOT_2026-12-23.md](docs/GRPO_PILOT_2026-12-23.md).
- **Full official How2Sign `test` split (`all_data.pt`, `2,342/2,342` clips, `0/2,342` video-ID overlap across all Setting B splits — external-checkpoint evaluations now frozen):**
  - **`none`**: norm BLEU-4 **`11.16`** (B1 `30.40`, WER `96.64%`), **`sacreBLEU-13a` `10.38`** (Setting B; same ballpark as paper's `9.79` Setting A, not apples-to-apples), `2,254/2,342` unique. Trails re-scored `Uni-Sign` pose-only (`14.94` norm BLEU-4).
  - `shuffle`: norm BLEU-4 `1.11` (WER `159.81%`, `13a` `1.04`)
  - `zero`: norm BLEU-4 `0.90` (WER `100.72%`, `13a` `0.89`, **`24/2,342`** unique mode collapse)
  - Per-video spread (`138` videos, `n ≥ 5`): min `0.25`, P25 `3.79`, median **`7.52`**, P75 `14.17`, max `53.95` (the 5-video `val` sample at `17.75` sat above P75; `WER = 96.64%` confirms uneven real-world reliability). Uses MoGloss pre-extracted keypoints; signer overlap not yet audited. See [docs/GROUNDING_RESULTS_2026-12-22.md](docs/GROUNDING_RESULTS_2026-12-22.md) and [docs/COMMERCIAL_DATA_AUDIT.md](docs/COMMERCIAL_DATA_AUDIT.md).
- **Head-to-head, same IDs (2026-12-22):** comparing Uni-Sign's released How2Sign test predictions with our MoGloss run on the common **2,342** IDs, Uni-Sign wins in-domain: norm B4 **`14.95`** (B1 `37.81`, WER `82.42%`, 13a **`14.51`**) vs MoGloss `11.16` / `30.40` / `96.64%` / `10.38`. On the same **156** CSK `oracle_025` spans with matched decoding, the ordering flips: MoGloss **`4.39`** norm B4 / Stream B4 **`9.34`** vs Uni-Sign `1.96` / `5.87` (Uni-Sign still grounded: none 1.96 vs shuffle 0.51 vs zero 0.28). **Decision: keep MoGloss as primary for the in-the-wild community translator; Uni-Sign is an in-domain specialist.** See [docs/UNISIGN_VS_MOGLOSS_2026-12-22.md](docs/UNISIGN_VS_MOGLOSS_2026-12-22.md).
- **Confidence/abstention calibration (CSK `156` spans, post-hoc, 2026-12-22):** `mean_token_prob` correlates with per-span Token-F1 (**Pearson r `0.683`**, Spearman `0.609`). `28/156` raw outputs had CSV-escaped quote artifacts; `10/10` known storybook leaks were quote-bearing. Quote cleanup removes the wrappers but not story text, so a separate `--flag-story-leaks` is needed; do not use generic `--flag-quote-leaks` by default (it also suppresses legitimate quoted translations such as `The word "echo"…`). With story-leak flag on, keeping `146/156` gives B4 `4.66` (baseline `4.39`); `mean_token_prob ≥ 0.45` keeps `86/156` at B4 **`6.40`**; `≥ 0.50` keeps `60/156` at **`8.71`**. **These are kept-subset scores, not free gains: coverages are 93.6% / 55.1% / 38.5%, and the threshold was not held-out validated.** See [docs/CONFIDENCE_CALIBRATION_2026-12-22.md](docs/CONFIDENCE_CALIBRATION_2026-12-22.md).
- **Confidence threshold validated on held-out How2Sign val (63 spans, 2026-12-22):** using the CSK-chosen `mean_token_prob ≥ 0.45` (story leaks filtered) raises val B4 from `17.75` to `18.54` while keeping `58/63` (92.1%) spans; `≥ 0.50` keeps `55/63` (87.3%) at `18.92`. No story/quote artifacts occurred on val; predictions exactly reproduce the earlier val run. This validates the gate on an independent in-domain set, though it is only 5 selected videos; full-test confidence scoring is still pending. Default remains `--min-confidence 0`.
- **CPU quantization gate for MoGloss (2026-12-22):** per-channel dynamic int8 is viable on a 4-thread CPU; fp32 remains the quality default. Full 2,342-clip How2Sign test: fp32 B4 `11.16` / B1 `30.40` / WER `96.64%` vs int8 B4 **`10.57`** / B1 `30.01` / WER `97.52%`; paired bootstrap Δ B4 **−0.58**, 95% CI **−0.89..−0.30** (1000 resamples). Out-of-domain CSK 156 spans: int8 `4.18` vs fp32 `4.39`; grounding none/shuffle/zero `4.18/0.29/0.35` vs `4.39/0.47/0.37`. Alternating timing: median `3.61→2.14 s/clip`; RSS `2.26→1.35 GB`; prequantized checkpoint `0.74 GB`, reload `4.1 s`, RSS `1.52 GB`; `--cpu-quantize` opt-in and save/load API added (100 tests pass). See [docs/CPU_QUANTIZATION_GATE_2026-12-22.md](docs/CPU_QUANTIZATION_GATE_2026-12-22.md).
- **Full H2S int8 confidence/abstention snapshot (post-hoc):** `mean_token_prob ≥ 0.45` keeps `2044/2342` (87.3%) at B4 `11.23` (vs `10.57` all); `≥0.50` keeps 74.0% at 12.26. 13 quote artifacts, 0 story leaks, 0 empty predictions; fp32 had 14 quote artifacts. Full-test confidence was recorded only for int8. See the quantization gate doc for the full table.
- **Multimodal architecture probes (2026-12-23, small-sample, reviewed) — SHuBERT is a grounded lead, not a promoted model:** InternVL 2.5 2B collapsed (`0.15` B4 on CSK 156); SHuBERT `checkpoint-11625` (MIT-tagged; a GSL fine-tune of an unpublished YouTube-ASL base) scored H2S 5-val `8.66` B4 / `82.08%` WER (n=63, 5 videos; in-domain MoGloss `17.75`–`17.96`) and CSK 156 `3.54` B4 / `19.68%` Tok-F1 (MoGloss `4.39` / `20.46%`; 68 vs 73 span wins, 15 ties), with subset controls `none > shuffle > zero` and a reference-selected oracle ceiling (`25.37%` CSK Tok-F1) that no reference-free router has realised. Full-set 24→12 fps frame-drop: within noise (H2S ΔB4 `+0.77` CI `[−2.00, +3.55]`; CSK `−0.29` CI `[−0.98, +0.36]`; a fresh 12 fps MediaPipe pass was not tested). `checkpoint-184000` is not published. One 1.625 s clip on local CPU took 33.7 s warm (≈20.7× real time; 91.3 s one-time model load; ~6.0 GB peak / ~3.5 GB steady RSS). **No change to `all_data.pt` + `smart-20 + rep/96`; do not start a SHuBERT adapter on this evidence.** See [docs/MULTIMODAL_PROBES_2026-12-23.md](docs/MULTIMODAL_PROBES_2026-12-23.md) and [docs/SHUBERT_FPS_ABLATION_2026-12-23.md](docs/SHUBERT_FPS_ABLATION_2026-12-23.md).

## Why there is still no public reproducible benchmark checked in

- **No data is included.** YouTube-ASL has to be re-scraped from YouTube (hours
  to days, rate-limited, some videos gone); How2Sign requires accepting its
  research-only terms; ASL Citizen requires requesting the dataset from
  Microsoft. See [THIRD_PARTY.md](THIRD_PARTY.md).
- **No checkpoints were retained.** Pre-revival checkpoints lived on a private
  Modal volume (`asl-training-data`) and the feature H5 files on a private
  Hugging Face dataset. Neither is available to anyone else.
- **No test split was ever evaluated.** The old training code loads only
  `train` and `val` splits. All reported numbers were validation numbers.
- **Metrics were printed, not saved.** There are no JSON/CSV logs, run
  directories, W&B/MLflow records, or seeds tied to any reported number.
- **The historical metrics disagree.** 2.36, 2.52, 2.63, and 2.78 all appear as
  "best BLEU" in different pre-revival docs, with no run IDs or configs tying
  them together.

So the honest statement is: no successful measured result exists here that can
be independently checked. The value in the repository is the pipeline, the
diagnostics, and the failure analysis in
[docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md).

## Historical results (not reproducible)

These were reported in the old README and pre-revival notes. They are kept for
context only. None has a retained artifact, and all were computed on a
validation split.

| Attempt | Pipeline | Reported metric (historical) | Reproducible |
|---|---|---|---|
| 1 | Mean-pooled CLIP frame features → T5-small decoder | BLEU-4 ≈ 0.03–0.48 after 30 epochs | No |
| 2 | MediaPipe + CLIP → Transformer gloss recognizer | BLEU 2.78, WER 99.91% | No |
| 3 | Attempt 2 + CTC auxiliary loss, weight 0.3 | BLEU 2.52, 30 epochs | No |
| 4 | Attempt 2 + CTC auxiliary loss, weight 0.6 | BLEU 2.63, 27 epochs (early stop) | No |
| — | "Modal best" noted in a pre-revival migration note (file since removed) | BLEU 2.36 | No; conflicts with the rows above |

Caveats for the table:

- BLEU came from an in-house, no-smoothing implementation (in the removed
  pre-revival trainer) that returns `0.0` when any n-gram count is zero; WER
  was over gloss tokens, not English text. Neither was validated against
  `sacrebleu` or `jiwer`.
- No held-out test split was used, and no metric log was kept.
- A "29% accuracy on 20 signs" note in an old extraction script (since removed
  from the tree) refers to a different isolated-sign experiment. It also has
  no retained artifact.

Do not compare these numbers to published sign-language translation work. They
are not comparable: the split, the metric implementation, and the data differ,
and none of it is verifiable.

## Reproducible today: the CPU smoke test

The revival adds `scripts/smoke_train.py`: a deterministic, CPU-only run on
synthetic landmark tensors. It checks that the model path (encode → decode →
loss → backward) executes and that metrics can be written. It does not measure
translation quality.

```bash
pip install -e ".[dev]"
make smoke
# equivalent to:
python scripts/smoke_train.py
```

It runs in under a minute without a GPU or any dataset, and writes:

- `runs/smoke/metrics.json` — `seed`, `steps`, `batch_size`, `device`,
  `wall_s`, `loss_start`, `loss_end`, `toy_token_accuracy`
- `runs/smoke/model.pt` — the toy checkpoint used by the inference CLI

Actual output, from `python scripts/smoke_train.py` (defaults:
`--steps 40 --batch-size 8 --out runs/smoke --seed 42`) on a CPU-only machine
running Python 3.12 / torch CPU in November 2026:

```json
{
  "seed": 42,
  "steps": 40,
  "batch_size": 8,
  "device": "cpu",
  "wall_s": 4.411,
  "loss_start": 1.584378072619438,
  "loss_end": 9.294285371197475e-06,
  "toy_token_accuracy": 1.0
}
```

The run takes roughly 5–15 seconds wall-clock on this machine depending on
load; the `wall_s` field covers the training loop only and is the one
non-deterministic value. Everything else is deterministic for a fixed seed:
repeated runs reproduced `loss_start`, `loss_end`, and `toy_token_accuracy`
exactly.

Interpretation: the loss falls to ~0 and toy token accuracy reaches 1.0, so the
encode → decode → loss → backward path is wired and learning. The toy corpus is
small and learnable by design, so saturation is expected; it proves plumbing,
not ASL ability. The absolute values are meaningless for ASL — the inputs and
targets are synthetic tensors, not real signing data.

## Current baseline (data required)

The primary current path is the official How2Sign split. It needs How2Sign
data and, for a real run, a GPU. The baseline now writes machine-readable
validation metrics and resumable checkpoints, but no trained checkpoint is
retained in this repository, so it is still not a reproducible benchmark.

```bash
python extract_how2sign_poses.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --splits train,val,test

python build_how2sign_h5.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --output how2sign_segments.h5

python train_seq2seq.py \
  --data how2sign_segments.h5 --save-dir runs/seq2seq_baseline --epochs 10

python scripts/evaluate_seq2seq.py \
  --data how2sign_segments.h5 \
  --checkpoint runs/seq2seq_baseline/best_checkpoint.pt \
  --split test --metrics-out runs/seq2seq_baseline/test_metrics.json
```

Notes:

- `train_seq2seq.py` selects the best checkpoint by validation BLEU-4 / WER
  (implemented with `sacrebleu` and `jiwer`) and writes `metrics.json`,
  `best_checkpoint.pt` and `latest_checkpoint.pt`.
- The attention-entropy ratio is now a diagnostic only. The seq2seq baseline
  can initialize from the pretrained encoder with
  `--pretrained-encoder checkpoints_temporal/best_encoder_weights.pt`
  (optionally `--freeze-encoder`), but no retained run has yet measured
  whether that helps.
- `scripts/evaluate_seq2seq.py` uses the checkpoint's training normalization
  and `max_src`; it refuses an H5 whose train statistics differ.
- The How2Sign segment builder computes normalization from training frames only.
- The older YouTube-ASL path remains available for a larger corpus. Its caches
  must have been written after the December 2026 time-grid fix; the segment
  split is video-level only and is not signer-held-out.

## What makes an in-repo commercial result citable

The external `MoGloss` / `Uni-Sign` runs above establish reference baselines on
research-only (`cc-by-nc-4.0`) checkpoints, and our 270-video `pose2t5_v1` run
(`BLEU-4 = 1.62`) proves grounding inside this repo. External-checkpoint
evaluations are now **frozen**. For our own **commercial-clean** model to be
considered reproducible and citable here, all of the following must exist:

1. An audited commercial-clean corpus and locked **signer-disjoint** split with
   documented chain of title (see
   [docs/COMMERCIAL_DATA_AUDIT.md](docs/COMMERCIAL_DATA_AUDIT.md)).
2. A deterministic training command (seed, config, hardware noted) that anyone
   with access to the corpus can run.
3. A retained checkpoint produced solely from commercial-clean inputs and
   permissively licensed backbones.
4. An evaluation script writing `metrics.json` (`sacrebleu`, `jiwer`,
   `none`/`shuffle`/`zero` controls, and per-video spread) over the locked
   held-out test split — **plus** semantic/Deaf-signer evaluation before any
   user-facing quality claim.
5. The command, outputs, and explicit comparison against our frozen external
   reference points recorded in this file.
