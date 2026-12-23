# SHuBERT cheap follow-up checks — 2026-12-23

**Status:** zero-training checks after reviewing the first multimodal probe. Colab session
`shub_fps_ablation` (T4) was created, used and stopped; `colab sessions` reports **0 active**;
balance reading afterwards **184.39** compute units (185.30 before the session). No shipped
default changed: **`all_data.pt`** stays the base and **`smart-20 + rep/96`** stays the app
default. Scripts and hashes are in `scripts/probes/shubert/` (`README.md`,
`provenance.json`); the main probe report is [MULTIMODAL_PROBES_2026-12-23.md](MULTIMODAL_PROBES_2026-12-23.md).

Three checks were queued:

1. full-set **12 vs 24 fps frame-drop** ablation on H2S 5-val (63 spans / 5 videos) + CSK 156
   (156 spans / 1 video), using the cached 24 fps landmarks;
2. is the translation base **`checkpoint-184000`** published anywhere → **no** (cannot score);
3. one short clip of SHuBERT on the **local CPU** (latency / RAM).

---

## 1. 12 vs 24 fps frame-drop ablation

### Method

- Same inputs as the original 24 fps probe: cached native-24 fps MediaPipe landmarks
  (`shubert_h2s24_landmarks.pkl.gz`, `shubert_landmarks_24fps.pkl.gz`) and the same
  640×360/24 fps RGB clips. No new landmark extraction.
- `run_shubert_gpu.py --stride 2` keeps **every 2nd frame in BOTH the RGB stream and the
  landmark sequence**, so the two stay aligned. `--stride 1` is the original path. Effective
  rate: 12.0 fps (H2S) and 11.988 fps (CSK).
- **Scope limitation:** this is frame-drop from **24 fps tracking**, not a fresh 12 fps
  MediaPipe pass. The earlier exploratory 12 fps path sampled frames *before* MediaPipe;
  MediaPipe Holistic is stateful across frames, so a genuine 12 fps capture/tracking pipeline
  can behave differently. This ablation tests whether keeping half of the 24 fps tracked
  stream changes the outputs — not whether re-tracking at 12 fps is equivalent.
- Decode unchanged: beam 4, `max_length=256`, no repetition penalty. **No shuffle/zero
  controls** in the ablation arms (`--ctrl-every 100000`); the original 24 fps JSON already
  has controls in it.
- T4, same Colab env as the probe. 12 fps arm: 668.2 s (H2S 188.1 s + CSK 453.6 s).
  A 24 fps stride-1 rerun (no controls) also ran: 1069.3 s (H2S 305 s + CSK 748 s); see the
  note on its JSON below.
- Raw text (no HTML unescaping), scored with `asl_metrics.compute_metrics` via
  `analyze_fps_ablation.py`; paired bootstrap over spans (1,000 resamples, seed 42).
  CSK is one video, so the bootstrap understates uncertainty (its 156 spans are correlated).
- 24 fps column = original probe JSON `shubert_24fps_results.json`
  (sha256 `d2fbf115fd351b624e9ae347859d0f5d0b0343fe7b6a3fe642a528595733e4cb`).
  12 fps = `shubert_ablation_12fps.json` (downloaded; sha256 see `provenance.json`).

### Results

| Set | fps | B4 | B1 | WER | unique | lenR (pred/ref) |
|---|---|---:|---:|---:|---:|---:|
| **H2S 5-val** (`63`, 5 videos) | 24 | `8.66` | `33.13` | `82.08%` | `63/63` | `0.876` |
| | 12 | `9.43` | `34.03` | `77.46%` | `63/63` | `0.832` |
| | Δ (12−24) | **`+0.77`** | `+0.90` | `−4.62 pp` | | |
| **CSK 156** (1 video) | 24 | `3.54` | `17.45` | `107.41%` | `156/156` | `0.848` |
| | 12 | `3.25` | `15.62` | `97.93%` | `152/156` | `0.683` |
| | Δ (12−24) | **`−0.29`** | `−1.83` | `−9.48 pp` | | |

Paired bootstrap (12 − 24 fps, per-span; CSK's single-video clustering is not modelled):

| Set | ΔB4 mean | 95% CI | p(ΔB4 > 0) | ΔWER mean | 95% CI |
|---|---:|---|---:|---:|---|
| H2S 5-val (`63`) | `+0.74` | `[−2.00, +3.55]` | `0.71` | `−4.70 pp` | `[−7.93, −1.59] pp` |
| CSK 156 (1 video) | `−0.29` | `[−0.98, +0.36]` | `0.18` | `−9.51 pp` | `[−16.34, −3.84] pp` |

(ΔWER mean above is the bootstrap mean; the point ΔWER in the first table is 12 fps minus
24 fps on the actual pairs. The summary JSON has the WER CI.)

Stream-level (per-video concatenation): H2S 24 fps `10.12` B4 / `80.10%` WER → 12 fps
`10.81` / `76.14%`; CSK 24 fps `7.44` / `90.92%` → 12 fps `7.36` / `86.27%`.

Per-video H2S 5-val B4 (mixed, n per video in brackets):

| video | n | 24 fps | 12 fps |
|---|---:|---:|---:|
| `DwlVtUKfv3s-5-rgb_front` | 7 | `21.31` | `13.38` |
| `bUFsn9GQsCg-8-rgb_front` | 15 | `9.17` | `7.01` |
| `Eh2AVkAQsxI-5-rgb_front` | 19 | `7.08` | `12.18` |
| `bb1Z5dw4N-s-8-rgb_front` | 12 | `4.10` | `6.51` |
| `_7uBzSGPQis-5-rgb_front` | 10 | `3.27` | `3.01` |

### Reading

- **No systematic collapse appeared under 24→12 fps frame-drop.** On these sets B4 changes
  by +0.77 (H2S) and −0.29 (CSK); both paired-bootstrap CIs include zero. (Scope limitation
  above: this is not a fresh 12 fps MediaPipe pass.) The per-video direction flips
  (tennis loses 7.9 B4, `Eh2AVkAQsxI` gains 5.1) — small-n noise dominates.
- WER is lower for 12 fps on both sets, but the CSK lenR falls from `0.848` to `0.683`
  (shorter outputs) and unique CSK predictions drop `156 → 152`, so the CSK WER "gain" is
  partly just fewer words. Do not read it as a clean win for 12 fps.
- The original `csk#2` single-span "12 fps collapses" example does **not** reproduce under
  this frame-drop pipeline:
  - 24 fps: `"The interpreter is reflecting me now and the face captioning center is similar."`
  - 12 fps frame-drop: `"The interpreter now refers me to using my current video and two closed captions again is the same."`
  - earlier write-up's 12 fps string: `"We're here today and we're here to show you how to continue working with the NAD Conference..."` (different path, not reproduced).
  Both current outputs are wrong in different ways; n=1 either way. The claim "SHuBERT
  requires native 24 fps" is **not supported by a 24→12 fps frame-drop**. Equally, these
  data do not establish that 12 fps is as good — CIs are wide — and they say nothing about
  a fresh 12 fps tracker (scope limitation above). Treat fps as a cost knob to measure, not
  a requirement.
- **Execution note (honesty):** the stride-1 24 fps rerun finished and its final aggregate
  numbers (`8.66 / 33.13`; `3.54 / 17.44`) matched the original probe exactly, but its JSON
  was not downloaded before the T4 was stopped, so it is not archived and a
  prediction-level equality check is not possible. The tables use the original 24 fps JSON
  (which has the controls); the 12 fps JSON is archived and hash-pinned.

---

## 2. `checkpoint-184000` publication check → not published

`checkpoint-11625/config.json` has `_name_or_path` =
`.../signlang-hf-translation-2/_outputs/yasl_shubertfinetune_layer0nosoftmax_byt5_4stream/checkpoint-184000`
and `trainer_state.json` shows the current model is a GSL fine-tune
(`gsl_merged_sentencesindependent_test/checkpoint-11625`, step 11625, epoch 30.02, best
BLEU-4 29.97). Checked on 2026-12-23:

- Hugging Face `ShesterG/SHuBERT` tree: only `models/checkpoint-11625/` and
  `models/checkpoint_836_400000.pt`. There is **no** `checkpoint-184000`.
- Hugging Face model search for `SHuBERT`: only `ShesterG/SHuBERT` (other hits are unrelated
  speech S-HuBERT models).
- GitHub `ShesterG/SHuBERT`: no weights in the repo, no releases.
- Project site `shubert.pals.ttic.edu`: links only Paper, Code and Demo; no checkpoint download links.
- The Space `TTIC-SHuBERT-ASLVideo-to-EnglishText/app.py` loads
  `checkpoint_836_400000.pt` as **`shubert_model_path`** (the pretrained SHuBERT encoder)
  and `checkpoint-11625` as the SLT translation model. `checkpoint_836_400000.pt` is therefore
  not the missing translation base.
- The authors' linked Drive folder (`SHuBERT_ckpts`) HTML lists `checkpoint_836_400000`,
  not `checkpoint-184000`.

**Conclusion:** `checkpoint-184000` is referenced only by a private path in the config; it is
not downloadable, so the planned "score 184000" arm could not be run. Only checkpoint-11625
(GSL fine-tune) is public for the translation task.

---

## 3. Local CPU one-clip latency / RAM

- Clip: H2S 5-val `bUFsn9GQsCg-8-rgb_front` span idx 12, 81.20–82.82 s → **39 frames at
  24.0 fps** (1.625 s), 640×360; the same span's 24 fps prediction in the probe was
  `"It s just a cute idea."`.
- Machine: Intel Core i7-8565U (4 cores / 8 logical), 15.9 GB RAM, no CUDA. **4 torch
  threads**, CPU, beam 4, max_length 256. Separate Python 3.10 venv (torch 2.2.0+cpu,
  transformers 4.30.2, MediaPipe 0.10.21, numpy 1.26.4, decord 0.6.0, fairseq v0.12.2
  source). It is not the repo `.venv`.
- Script: `scripts/probes/shubert/bench_cpu_one_clip.py`; full JSON
  `D:\asl_data\samples\shubert_cpu_bench.json`.

| stage | wall time |
|---|---:|
| MediaPipe landmarks (holistic + face + hands, re-extracted) | 6.645 s (5.87 fps on 39 frames) |
| model load (DINOv2 face + hand, ByT5, SHuBERT) | 91.253 s |
| hand/face crops + pose features | 0.216 s |
| 3× DINOv2 features (39 frames each stream) | 19.349 s |
| ByT5 beam-4 generation (24 new tokens) | 7.444 s |
| **total wall including load** | **130.542 s** |
| warm per-clip excluding load | **33.654 s** for a 1.625 s clip → **≈20.7× real time** |
| peak working set | **6041.8 MB** (6013.8 MB already at end of model load; peak during features; **steady state after load ≈3.5–3.6 GB**, final 3478.9 MB) |
| unbucketed import/startup | 5.6 s (130.542 − sum of the five stages) |

The CPU prediction was **identical** to the GPU 24 fps baseline (`"It s just a cute idea."`),
so this is the same pipeline, not a broken substitute. One clip is a feasibility signal, not
a throughput benchmark; but it is enough to say the current CPU-only localhost app cannot
swap in SHuBERT: ~34 s per 1.6 s clip, plus a ~91 s one-time load and a ~6 GB peak / ~3.5 GB
steady-state footprint (still ≈2.3× the int8 MoGloss reload RSS of 1.52 GB), versus the
shipped MoGloss app at ~4 min for a 76 s clip (~1.5 GB RSS) with RTMPose taking the bulk.
A 76 s clip would be on the order of 25–30 min by this linear scaling (not measured;
generation on longer sequences could be worse). A GPU/service or much more work on
quantization/pruning would be needed for any user-facing SHuBERT path. Note the local venv
ended at numpy 1.26.4 (MediaPipe installed it; the GPU run used 1.24.3) yet reproduced the
GPU output exactly for this span.

---

## 4. Decision after the cheap checks

The cheap checks removed the two main cheap-action justifications: frame-dropping 24→12 fps
is within noise on this data (a fresh 12 fps tracker is untested, so fps remains a cost knob
to measure), and SHuBERT is not CPU-app viable (≈20× real time; ~6 GB peak / ~3.5 GB
steady). `checkpoint-184000` cannot be scored. That leaves:

- **(a) Reference-free agreement / abstention.** Only worth a *small* first step **with no
  new compute**: take the existing 219 spans and test whether any reference-free signal
  (MoGloss `mean_token_prob`, SHuBERT sequence/beam score if it can be recomputed cheaply,
  inter-model agreement, output length/repetition) can pick the per-span winner better than
  always-MoGloss, using **leave-one-video-out over the 5 H2S videos**. Treat CSK (one video)
  as descriptive only — tuning on it is not validation. **Interpretation guard:** H2S is
  MoGloss's in-domain set (45 wins vs 15 for SHuBERT; 17.75 vs 8.66 B4), so that test is
  stacked in favour of always-MoGloss. A negative there closes only *in-domain* fusion, not
  the out-of-domain question; CSK (one video) cannot answer that either. The real bottleneck
  is **multi-video out-of-domain evaluation** — more independent captioned ASL videos beyond
  the single CSK video — before any fusion or model decision.
- **(b) Bounded SHuBERT adapter.** Do **not** start it now. Zero-shot SHuBERT is below
  MoGloss on both sets, and a real attempt needs (i) SHuBERT's own full-H2S-test baseline —
  about 2,342 clips at 24 fps MediaPipe on local CPUs plus a T4 pass (hours, multiple compute
  units) — before any comparison, and (ii) a pre-registered hypothesis different from the
  failed GRPO reward, with a stated compute envelope. The 63-span H2S and 156-span CSK
  numbers can choose whether to try, never whether to promote. No training was run here and
  no GPU session remains active.

**Recommendation:** do not spend on (b). If any next step is taken, do the zero-compute (a)
feasibility check first, with the video-level rule stated above; otherwise keep MoGloss
`all_data.pt` + `smart-20 + rep/96` and stop here.
