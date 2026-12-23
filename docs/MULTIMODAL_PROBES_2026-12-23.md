# Multimodal Architecture Probes — 2026-12-23

**Status after review (2026-12-23, same day):** first-pass probe results on small samples.
SHuBERT is a genuinely grounded lead that deserves cheap follow-up checks; it is **not** a
proven second pillar. The "complementary" table below is a reference-selected oracle
ceiling, the initial "requires 24 fps" claim rested on one span, and the H2S comparison is
in-domain MoGloss vs out-of-domain SHuBERT. Revised caveats are at the top; the scripts and
provenance that back every number are in `scripts/probes/shubert/`
(`README.md`, `provenance.json`). The full-set 12-vs-24 fps ablation is in
[SHUBERT_FPS_ABLATION_2026-12-23.md](SHUBERT_FPS_ABLATION_2026-12-23.md). Nothing here
changes the shipped default (`all_data.pt`, `smart-20 + rep/96`).

## Evidence caveats (read before citing)

1. **Tiny, clustered samples.** H2S 5-val = **5 videos / 63** human-written spans; CSK 156 =
   **156 spans from ONE** 23.4 min video. SHuBERT has **no** evaluation on the 2,342-clip
   How2Sign test set. A per-span bootstrap treats the 156 CSK spans as independent, which
   understates uncertainty because they share one video.
2. **Not an equal-training comparison.** MoGloss `all_data.pt` is How2Sign-trained.
   `checkpoint-11625` is a GSL (Greek Sign Language) fine-tune layered on a YouTube-ASL
   translation checkpoint (from its `config.json` `_name_or_path` and `trainer_state.json`)
   and was not trained on How2Sign. Its lower H2S score is an expected in-/out-of-domain
   difference, not an architecture ranking. Equal-training would require fine-tuning both.
3. **"Complementarity" is a reference-selected upper bound, not a router.** Oracle picks the
   better prediction *per span using the reference*. SHuBERT wins 68 vs MoGloss 73 of 156
   CSK spans (15 ties) — a coin flip (two-sided binomial p ≈ 0.74), so there is no evidence
   that either is better per span. The oracle's +4.91 pp Tok-F1 / +1.10 B4 is selection, not
   a gain any reference-free system has shown. Any fusion router has to be trained/tuned on
   held-out **videos** and tested elsewhere.
4. **"Requires 24 fps" was one span (csk#2, n=1).** The full-set frame-drop ablation is
   reported in [SHUBERT_FPS_ABLATION_2026-12-23.md](SHUBERT_FPS_ABLATION_2026-12-23.md)
   (the single-span observation below is kept for provenance, not as a conclusion).
   **Result: no systematic collapse under 24→12 fps frame-drop** — ΔB4 (12−24) `+0.77` on
   H2S (95% CI `[−2.00, +3.55]`) and `−0.29` on CSK (`[−0.98, +0.36]`), and the original
   csk#2 collapse string did not reproduce under this frame-drop pipeline. **Scope:** this
   drops every 2nd frame after 24 fps MediaPipe tracking; it is not a fresh 12 fps MediaPipe
   pass (MediaPipe Holistic is stateful across frames), so a real 12 fps capture pipeline
   remains untested. 12 fps is not proven equal either; fps is a cost knob, not a hard
   requirement; 24 fps doubles MediaPipe landmark cost vs 12 fps.
5. **License is a tag, not an audit.** The Hugging Face model repo is tagged `mit`, but its
   model card is empty (the README is 24 bytes); the GitHub repo README says the project is
   "primarily under the MIT license". Training data (YouTube-ASL base; GSL fine-tune) and
   upstream components (DINOv2 face/hand weights, ByT5) terms were **not** audited. Track A
   (non-commercial/community use) still applies; do not describe this as an MIT-cleared stack.
6. **Reproducibility is after-the-fact.** Scripts and provenance were committed after the
   probe, curated from the scratch scripts. Raw outputs stay outside git in
   `D:\asl_data\samples\` and `gdrive:ASL_PROJECT_Colab/samples/`. The base translation
   checkpoint `checkpoint-184000` is **not publicly available**, so it could not be scored;
   see `scripts/probes/shubert/provenance.json`.

**Bottom line (numbers unchanged):** Two multimodal ASL→English architectures were probed on
`H2S 5-val` (63 spans, 5 videos) and `CSK 156` (156 spans, 1 video) against
`MoGloss all_data.pt`:

1. **`PhoenixHu/finetune_internvl2_5_how2sign_openasl_2b_1224` (`checkpoint-4937`, raw-pixel
   `InternVL 2.5 2B`) — REJECTED** at this scale (`2.11` H2S / `0.15` CSK B4). It collapses
   to generic OpenASL/interview boilerplate out-of-domain.
2. **`ShesterG/SHuBERT` (`checkpoint-11625`, MIT-tagged, ACL 2025 — multi-stream RGB
   `DINOv2` face+hands + body pose + `ByT5-base`) — grounded and worth a cheap follow-up.**
   Trails in-domain `MoGloss` on H2S 5-val (`8.66` vs `17.75`–`17.96` B4), and on CSK is
   close on token-F1 (`19.68%` vs `20.46%`) but lower on B4 (`3.54` vs `4.39`) and WER
   (`107.30%` vs `99.1%`). On 156 CSK spans from one video it wins 68 vs MoGloss's 73 (15
   ties). Whether it is "complementary" to MoGloss without a reference is **untested**.

---

## 1. Four-Way Side-by-Side Comparison

| Model | License | Input | H2S 5-val (`63`) B4 | H2S 5-val WER | CSK `156` B4 | CSK `156` B1 | CSK `156` Stream B4 | CSK `156` WER | CSK `156` Tok-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`MoGloss all_data.pt`** | CC BY-NC 4.0 | RTMPose 12 fps | **`17.75`–`17.96`** | **`74.48%`** | **`4.39`** | **`18.55`** | **`9.34`** | `99.1%` | **`20.46%`** |
| **`SHuBERT ckpt-11625`** | MIT tag† | RGB DINOv2 (face+hands) + pose, **24 fps** | `8.66` (`10.12` stream) | `82.08%` (`80.10%` stream) | `3.54` | `17.44` | `7.44` | `107.30%` (`90.92%` stream) | `19.68%` |
| `Uni-Sign` pose-only | Research | Pose (H2S specialist) | *(14.95 full 2,342 test)* | — | `1.96` | — | `5.87` | `101.9%` | — |
| `InternVL 2.5 2B` ckpt-4937 | Research | Raw RGB (32 frames) | `2.11` | `95.87%` | `0.15` | `4.01` | `1.54` | `96.77%` | `9.29%` |

† MIT is the Hugging Face licence tag (model card empty); upstream weights/training-data
terms are not audited — see caveat 5. *(MoGloss H2S 5-val `17.75` is from
`h2s_val_conf_results.json`; fresh GPU re-baseline was `17.96 / 74.48%`. SHuBERT CSK numbers
above are HTML-unescaped; raw was `3.54 / 17.45 / 107.41% / 7.44 stream`. The H2S 5-val and
CSK token-F1 values use the same sets as `compare_probes.py`.)*

The H2S and CSK rows are **not** a like-for-like training comparison (caveat 2): MoGloss is
the in-domain H2S anchor; CSK is out-of-domain for both.

---

## 2. Grounding Controls (`none` / `shuffle` / `zero`)

### `SHuBERT checkpoint-11625` (native `24.0 fps` H2S / `23.976 fps` CSK, `beam=4`, `max_length=256`)

Shuffle/zero controls were run on every 4th span only (`ctrl_every=4`). The first version of
this document compared the full-set `none` (n=63 / n=156) with subset controls
(n=16 / n=39). Recomputing `none` on the **same** control subset gives the matched values
below (computed from `shubert_24fps_results.json`):

| Benchmark | Split | `n` | B4 | B1 | WER | Unique |
|---|---|---:|---:|---:|---:|---:|
| `H2S 5-val` | **`none`** | `63` | `8.66` | `33.13` | `82.08%` | `63/63` |
| `H2S 5-val` | `shuffle` (seed 42+i) | `16` | `1.23` | `14.42` | `131.66%` | `16/16` |
| `H2S 5-val` | `zero` | `16` | `0.00` | `0.00` | `99.11%` | `10/16` |
| `H2S 5-val` | `none` **on the same 16** | `16` | **`11.05`** | — | `75.44%` | — |
| `CSK 156` | **`none`** | `156` | `3.54` | `17.44` | `107.30%` | `156/156` |
| `CSK 156` | `shuffle` | `39` | `0.69` | `9.36` | `138.82%` | `39/39` |
| `CSK 156` | `zero` | `39` | `0.01` | `0.03` | `99.13%` | `11/39` |
| `CSK 156` | `none` **on the same 39** | `39` | **`4.34`** | — | `118.90%` | — |

So the qualitative ordering `none > shuffle > zero` holds on the matched subsets (n=16 / 39),
and the probe is not a no-input shortcut. This is still a subset control, not a full-set
ablation.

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

## 3. Single-span observation (previously over-stated as "SHuBERT Requires Native 24 fps")

On `CSK[2]` (*"The interpreter is now echoing what I'm saying right now..."*, 182 frames at
23.976 fps):
- **At native `23.976 fps` (`182` frames):** `"The interpreter is reflecting me now and the face captioning center is similar."`
- **Frame-dropped to `12.0 fps` (`91` frames):** `"We're here today and we're here to show you how to continue working with the NAD Conference..."` (collapsed)

That is **n=1** (`csk#2`) and was the sole basis for the original fps conclusion. The
full-set frame-drop ablation (63 + 156 spans, both strides re-run with the same script) is
in [SHUBERT_FPS_ABLATION_2026-12-23.md](SHUBERT_FPS_ABLATION_2026-12-23.md); treat that as
the evidence, not this anecdote.

---

## 4. Complementarity: a reference-selected oracle ceiling, not a router

Head-to-head span comparison. "Oracle" = pick the higher-token-F1 prediction per span
**using the reference**. This is an upper bound, not an executable router:

| Set | `MoGloss` | `SHuBERT` | Oracle(`M`, `S`) | `SHuBERT` wins / `MoGloss` wins / ties |
|---|---:|---:|---|---|
| **`CSK 156`** (out-of-domain, 1 video) | `20.46%` F1 / `4.39` B4 | `19.68%` F1 / `3.54` B4 | **`25.37%` F1 (`+4.91 pp`) / `5.49` B4 (`+1.10`) / `22.76` B1 (`+4.21`) / `97.93%` WER** | **`68` / `73` / `15`** |
| `H2S 5-val` (`63`, 5 videos) | `44.27%` F1 / `17.75` B4 | `35.51%` F1 / `8.66` B4 | `46.87%` F1 (`+2.60 pp`) / `18.39` B4 (`+0.64`) | `15` / `45` / `3` |

68 vs 73 is a tie (two-sided binomial p ≈ 0.74 on n=141 decided spans). The oracle's gain is
the expected benefit of choosing the max of two noisy systems with the answer key in hand;
it is not evidence that a usable selector exists. CSK is 156 spans from one video, and any
H2S oracle number is based on 5 videos.

Representative `CSK` spans where SHuBERT recovers content MoGloss misses (cherry-picked;
illustrative only):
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

Cleanliness audit on `SHuBERT CSK 156`: **`0` CSV quote artifacts**, **`0` empty outputs**,
`2` HTML entities (`&gt;&gt;` from YouTube-style captions). Provenance of the checkpoint
(from the published model metadata): `checkpoint-11625` was fine-tuned from
`yasl_shubertfinetune_layer0nosoftmax_byt5_4stream/checkpoint-184000` on
`gsl_merged_sentencesindependent_test` (not How2Sign); that explains both its lower H2S score
and the possibility of stronger open-domain CSK behaviour. The base `checkpoint-184000` is
not published (see `scripts/probes/shubert/provenance.json`).

---

## 5. Artifacts & Compute Cost

- Scripts + provenance: `scripts/probes/shubert/` (this review) and
  `scripts/probes/internvl/run_ivl_probe.py`.
- Local archives (off-repo):
  - `D:\asl_data\samples\ivl_probe_results.json`
  - `D:\asl_data\samples\shubert_24fps_results.json` (sha256 `d2fbf115…e4cb`)
  - `D:\asl_data\samples\shubert_h2s24_landmarks.pkl.gz` (sha256 `140fa7ee…9d78`, 63 clips / 12,190 frames)
  - `D:\asl_data\samples\shubert_landmarks_24fps.pkl.gz` (CSK only, sha256 `14d3c8ed…2a3f`, 156 clips / 30,621 frames)
  - `D:\asl_checkpoints\shubert\h2s_val_24fps\` (five 640×360 @24 fps clips)
- Drive backups: `gdrive:ASL_PROJECT_Colab/samples/` (four files above).
- Checkpoint-11625 `pytorch_model.bin` sha256 `cb605058abf7fd50b80f055fe8a6e271ed64f04ef7b1b450c7a364f88495526a`
  (2,683,976,334 bytes); ByT5-base `4651bb6e…254a6`; DINOv2 fine-tuned face/hand in
  `provenance.json`. Weights are not in git.
- Colab T4 compute:
  - `InternVL 2.5 2B` (`probe_ivl`): completed in `838 s`.
  - `SHuBERT` GPU-only (`probe_shub`): completed in `1,191 s` (~`0.55` units incl. setup);
    `0` active sessions after it finished, **`185.30` compute units** remaining at the time.
  - Note: MediaPipe extraction ran on local CPUs (Windows 6 threads + `arch` 4 threads with
    940MX EGL) at zero Colab cost.

---

## 6. Next Steps (after the review + cheap checks)

The cheap zero-training checks are **done** (details:
[SHUBERT_FPS_ABLATION_2026-12-23.md](SHUBERT_FPS_ABLATION_2026-12-23.md)):
- full-set 24→12 fps frame-drop ablation → **within noise** (H2S ΔB4 `+0.77`, 95% CI
  `[−2.00, +3.55]`; CSK `−0.29`, `[−0.98, +0.36]`); the original csk#2 collapse string did
  not reproduce under the frame-drop pipeline. **Scope:** frame-drop after 24 fps tracking,
  not a fresh 12 fps MediaPipe pass (Holistic is stateful across frames);
- `checkpoint-184000` → **not published** (cannot be scored);
- one 1.625 s clip on local CPU → 130.5 s wall including a 91.3 s model load (33.7 s warm,
  ≈20.7× real time), peak RSS 6041.8 MB at load (~3.5 GB steady state); **not viable for
  the CPU-only app**. Its prediction matched the GPU 24 fps baseline exactly.

After those results:
1. **Reference-free agreement/abstention** — if any next step is taken, first do a
   zero-compute feasibility check on the existing 219 spans using **leave-one-video-out over
   the 5 H2S videos** (CSK's single video is descriptive only). Signals: MoGloss
   `mean_token_prob`, SHuBERT sequence/beam score, inter-model agreement, length/repetition.
   If no preselected signal selects better than always-MoGloss on held-out videos, that
   closes only **in-domain** (H2S) fusion — H2S is stacked for MoGloss (45 vs 15 span wins,
   in-domain). It does not settle the out-of-domain question, and CSK (one video) cannot
   either. The real bottleneck is **multi-video out-of-domain evaluation**: more independent
   captioned ASL videos beyond CSK. The oracle table above is not that evidence.
2. **Bounded SHuBERT adapter** — only with a stated compute envelope and a different
   hypothesis from the failed GRPO run; first needs SHuBERT's own baseline on the full
   H2S test (same paired full-test comparison MoGloss has), plus CSK and none/shuffle/zero.
   The 5-video val may choose whether to try, never whether to promote. **Not recommended
   now** — the zero-shot numbers are below MoGloss on both sets and the full-test baseline
   alone costs hours of 24 fps MediaPipe extraction plus T4 time.

The GRPO lesson stands: a 63-span gain is not evidence; the gate is the full test with CIs
+ CSK + none/shuffle/zero, and the shipped app default stays `all_data.pt` + `smart-20 + rep/96`.
