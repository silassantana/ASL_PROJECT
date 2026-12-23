# Multimodal Architecture Probes — 2026-12-23

**Bottom line:** Two fundamentally different multimodal ASL→English architectures were probed on the exact same `H2S 5-val` (`63` human-written spans) and `CSK 156` (`oracle_025`, `23.4 min` in-the-wild) benchmarks against our primary base **`MoGloss all_data.pt`**:

1. **`PhoenixHu/finetune_internvl2_5_how2sign_openasl_2b_1224` (`checkpoint-4937`, raw-pixel `InternVL 2.5 2B`):** **REJECTED** (`2.11` H2S / `0.15` CSK). Collapses to generic OpenASL/interview boilerplate out-of-domain.
2. **`ShesterG/SHuBERT` (`checkpoint-11625`, `MIT` license, ACL 2025 — multi-stream RGB `DINOv2` face+hands + body pose + `ByT5-base`):** **STRONG, GENUINELY GROUNDED, AND COMPLEMENTARY.** Trails `MoGloss` in-domain on `H2S 5-val` (`8.66` vs `17.75`–`17.96` B4), but **nearly ties `MoGloss` out-of-domain on `CSK 156` token-F1 (`19.68%` vs `20.46%`)**, winning `68/156` spans head-to-head and clearly beating both `Uni-Sign` (`1.96`) and `InternVL 2.5 2B` (`0.15`).

---

## 1. Four-Way Side-by-Side Comparison

| Model | License | Input | H2S 5-val (`63`) B4 | H2S 5-val WER | CSK `156` B4 | CSK `156` B1 | CSK `156` Stream B4 | CSK `156` WER | CSK `156` Tok-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MoGloss all_data.pt`** | CC BY-NC 4.0 | RTMPose 12 fps | **`17.75`–`17.96`** | **`74.48%`** | **`4.39`** | **`18.55`** | **`9.34`** | `99.1%` | **`20.46%`** |
| **`SHuBERT ckpt-11625`** | **MIT** | RGB DINOv2 (face+hands) + pose, **24 fps** | `8.66` (`10.12` stream) | `82.08%` (`80.10%` stream) | `3.54` | `17.44` | `7.44` | `107.30%` (`90.92%` stream) | `19.68%` |
| `Uni-Sign` pose-only | Research | Pose (H2S specialist) | *(14.95 full 2,342 test)* | — | `1.96` | — | `5.87` | `101.9%` | — |
| `InternVL 2.5 2B` ckpt-4937 | Research | Raw RGB (32 frames) | `2.11` | `95.87%` | `0.15` | `4.01` | `1.54` | `96.77%` | `9.29%` |

*(MoGloss H2S 5-val `17.75` is from `h2s_val_conf_results.json`; fresh GPU re-baseline was `17.96 / 74.48%`. SHuBERT CSK numbers above are HTML-unescaped; raw was `3.54 / 17.45 / 107.41% / 7.44 stream`.)*

---

## 2. Grounding Controls (`none` / `shuffle` / `zero`)

### `SHuBERT checkpoint-11625` (native `24.0 fps` H2S / `23.976 fps` CSK, `beam=4`, `max_length=256`)

| Benchmark | Split | `n` | B4 | B1 | WER | Unique |
|---|---|---:|---:|---:|---:|---:|
| `H2S 5-val` | **`none`** | `63` | **`8.66`** | **`33.13`** | **`82.08%`** | `63/63` |
| `H2S 5-val` | `shuffle` (seed 42+i) | `16` | `1.23` | `14.42` | `131.66%` | `16/16` |
| `H2S 5-val` | `zero` | `16` | `0.00` | `0.00` | `99.11%` | `10/16` |
| `CSK 156` | **`none`** | `156` | **`3.54`** | **`17.44`** | **`107.30%`** | `156/156` |
| `CSK 156` | `shuffle` (seed 42+i) | `39` | `0.69` | `9.36` | `138.82%` | `39/39` |
| `CSK 156` | `zero` | `39` | `0.01` | `0.03` | `99.13%` | `11/39` |

Per-video `H2S 5-val` breakdown (`SHuBERT`, `24 fps`):
- `DwlVtUKfv3s-5-rgb_front` (`n=7`, tennis): `B4=21.31`, `B1=45.65`, `WER=72.59%`
- `bUFsn9GQsCg-8-rgb_front` (`n=15`): `B4=9.17`, `B1=35.17`, `WER=85.84%`
- `Eh2AVkAQsxI-5-rgb_front` (`n=19`): `B4=7.08`, `B1=31.72`, `WER=78.64%`
- `bb1Z5dw4N-s-8-rgb_front` (`n=12`): `B4=4.10`, `B1=28.34`, `WER=79.49%`
- `_7uBzSGPQis-5-rgb_front` (`n=10`): `B4=3.27`, `B1=26.28`, `WER=102.31%`

### `InternVL 2.5 2B checkpoint-4937` (`max_frames=32`)
- `H2S 5-val` (`63`): `B4=2.11`, `B1=11.66`, `WER=95.87%`, `63/63` unique. Zero control (`n=15`): `B4=0.19`, `B1=4.87`, `WER=96.58%` (output collapsed to `"<i> You said that.</i> <i> You said that!</i>"`).
- `CSK 156`: `B4=0.15`, `B1=4.01`, `WER=96.77%`, `Tok-F1=9.29%`, `stream B4=1.54` (`WER=91.65%`), `156/156` unique. Outputs collapsed to generic OpenASL/interview boilerplate (e.g., `"We are here at the NAD Conference."`, `"We are here at the Gallaudet Diversity Center."`).

---

## 3. Critical Finding #1: `SHuBERT` Requires Native `24 fps`

On `CSK[2]` (*"The interpreter is now echoing what I'm saying right now..."*):
- **At native `23.976 fps` (`182` frames):** `"The interpreter is reflecting me now and the face captioning center is similar."`
- **Downsampled to `12.0 fps` (`91` frames):** `"We're here today and we're here to show you how to continue working with the NAD Conference..."` (complete collapse)

Consequently, we did **not** evaluate `SHuBERT` on the `12 fps` `videos_360p` H2S copies — we re-exported the 5 exact raw `24.0 fps` H2S val videos from `D:\how-to-sign\raw_videos\` to `640×360 @ 24.0 fps`, extracted MediaPipe landmarks locally (`arch`: `63` H2S clips, `12,190` frames in `751 s`; Windows: `156` CSK clips, `30,621` frames in `2,056 s`), and ran GPU-only `DINOv2` + `ByT5` on Colab T4 (`1,191 s`).

---

## 4. Critical Finding #2: Massive Complementarity Between `MoGloss` and `SHuBERT`

Head-to-head span comparison (`tokF1` oracle picks the better prediction per span — upper bound, **not** an executable router):

| Set | `MoGloss` | `SHuBERT` | Oracle(`M`, `S`) | `SHuBERT` wins / `MoGloss` wins / ties |
|---|---:|---:|---:|---|
| **`CSK 156`** (out-of-domain) | `20.46%` F1 / `4.39` B4 | `19.68%` F1 / `3.54` B4 | **`25.37%` F1 (`+4.91 pp`) / `5.49` B4 (`+1.10`) / `22.76` B1 (`+4.21`) / `97.93%` WER** | **`68` / `73` / `15`** |
| `H2S 5-val` (`63`) | `44.27%` F1 / `17.75` B4 | `35.51%` F1 / `8.66` B4 | `46.87%` F1 (`+2.60 pp`) / `18.39` B4 (`+0.64`) | `15` / `45` / `3` |

Representative `CSK` wins where `SHuBERT` reads the actual signing while `MoGloss` hallucinates:
- `csk#48` (`SHuBERT` `65%` F1 vs `MoGloss` `6%`):
  - **Ref:** *"In 2020, I had the huge honor to perform the national anthem and America the"*
  - **`SHuBERT`:** `"In 2020, I got a big honor to sign the national anthem and the American beauty."`
  - **`MoGloss`:** `"It's the same as Los Angeles, but it's a much bigger city. Los Angeles is a big city."`
- `csk#49` (`58%` vs `20%`):
  - **Ref:** *"Beautiful at the Super Bowl on behalf of the National Association for the Deaf."*
  - **`SHuBERT`:** `"I am at the National Association of the Deaf (NAD)."`
  - **`MoGloss`:** `"I'm a junior in high school, and I was the only Deaf student at that time."`
- `csk#105` (`78%` vs `52%`):
  - **Ref:** *"states. It's a shame. I feel like the deaf community is a very visual"*
  - **`SHuBERT`:** `"I feel like the Deaf community is very visual."`
  - **`MoGloss`:** `"I felt like the Deaf community was very visible."`

Cleanliness audit on `SHuBERT CSK 156`: **`0` CSV quote artifacts**, **`0` empty outputs**, `2` HTML entities (`&gt;&gt;` from YouTube-style captions). Note: `checkpoint-11625` was fine-tuned from `yasl_shubertfinetune_layer0nosoftmax_byt5_4stream/checkpoint-184000` on `gsl_merged_sentencesindependent_test` (not How2Sign), which likely explains both its lower `H2S` score and its strong open-domain `CSK` generalization.

---

## 5. Artifacts & Compute Cost

- Local archives (off-repo):
  - `D:\asl_data\samples\ivl_probe_results.json`
  - `D:\asl_data\samples\shubert_24fps_results.json`
  - `D:\asl_data\samples\shubert_h2s24_landmarks.pkl.gz` (`3.67 MB`, `12,190` frames)
  - `D:\asl_data\samples\shubert_landmarks_24fps.pkl.gz` (`7.40 MB`, `30,621` frames)
- Drive backups: `gdrive:ASL_PROJECT_Colab/samples/` (all four files above).
- Colab T4 compute:
  - `InternVL 2.5 2B` (`probe_ivl`): completed in `838 s`.
  - `SHuBERT` GPU-only (`probe_shub`): completed in `1,191 s` (~`0.55` units incl. setup); `0` active sessions remain, **`185.30` compute units** remaining.
  - Note: MediaPipe extraction ran entirely on local CPUs (Windows 6 threads + `arch` 4 threads with 940MX EGL) at zero Colab cost.

## 6. Recommended Next Step

Keep **`MoGloss all_data.pt` as the primary default** for now, **do not pursue `InternVL 2.5 2B` further**, and prioritize **`SHuBERT` (`MIT`, RGB face+hand+pose)** as a genuine second pillar:
1. **Confidence/agreement & fusion test (cheap, zero retraining):** Evaluate whether scoring agreement or confidence between `MoGloss` and `SHuBERT` (two genuinely orthogonal architectures: RTMPose+T5 vs DINOv2-RGB+ByT5) flags hallucinations reliably on `CSK` and `H2S` — and/or try a small LLM/ByT5 ranker/fuser on held-out `val`.
2. **Fine-tune / evaluate `SHuBERT` (`MIT`) on How2Sign + clean YT-ASL:** Since `checkpoint-11625` was **not** fine-tuned on How2Sign (yet already matches `MoGloss` on `CSK` F1 and carries MIT licensing with real face/hand visual features!), testing a **SHuBERT multi-domain adapter** (or evaluating its YouTube-ASL base `checkpoint_836_400000.pt`) is the highest-leverage model-quality experiment we have found so far.
