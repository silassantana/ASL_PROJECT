# Segmentation A/B on the held-out 5-video How2Sign val set — 2026-12-23

**Question:** how much of the weak app transcript is app-inflicted by fixed 6 s
windowing, and which automatic segmentation should the app use?

**Setup:** all five val videos (63 human reference spans), RTMPose features
extracted once locally (12 fps), then every arm decoded identically with the
reference-span/oracle configuration: fp32 `all_data.pt`, 4 beams,
`max_new_tokens=64`, `no_repeat_ngram_size=3`, `repetition_penalty=1.2`,
`min_hand_frac=0.0`, no confidence/story gate. SRTs scored with
`eval_video_vs_subtitles.py --pred-srt`; this report uses the segmentation-invariant
**stream** B4/WER (the per-span metric depends on boundaries).
Artifacts: `D:\asl_data\h2s_seg_ab\` (`variant_scores.json`,
`oracle_scores.json`, `run_seg_ab.py`, variant SRTs, cached features).

| Arm | segments | stream B4 | stream B1 | stream WER | stream Tok-F1 | length ratio |
|---|---:|---:|---:|---:|---:|---:|
| fixed 6 s (current app style) | 106 | 17.23 | 51.04 | 96.78% | 58.28% | 1.275 |
| fixed 12 s | 55 | 18.50 | 56.63 | 87.04% | 59.43% | 1.140 |
| fixed 16 s | 42 | 19.45 | 58.16 | 84.39% | 59.41% | 1.052 |
| smart, max 10 s | 65 | 17.26 | 52.23 | 92.65% | 55.69% | 1.182 |
| **smart, max 20 s** | **33** | **21.13** | **59.79** | **82.99%** | 57.66% | **0.998** |
| oracle reference spans (fresh re-baseline) | 63 | 19.72 | 59.33 | **72.75%** | **59.11%** | 0.961 |

Reference: 1,211 words, 63 spans. The oracle re-baseline is close to the
previously reported 19.60 stream B4 / 72.3% WER (fresh feature extraction
produced a slightly different 17.96 span B4 vs the earlier 17.75).

## Reading

- **Segmentation matters, but does not solve the model.** Relative to fixed 6 s,
  smart-20 raises stream B4 by **+3.90**, lowers stream WER by **13.8 points**,
  and brings length ratio from 1.275 to 0.998. It never worsens WER vs fixed 6 s
  on any of the 5 videos.
- But compared with the oracle spans, smart-20 has **+10.2 points WER** and
  tok-F1 57.66% vs 59.11%. Its B4 is *higher* than the oracle on this tiny set,
  while WER is worse: this is not a clean win over the oracle, and only 5 videos
  / 63 references are used.
- smart-20 emits 33 segments vs 63 oracle references (longer spans, some
  cross-sentence); fixed 16 s is close on B4/WER with 42 segments and slightly
  better tok-F1. Treat the ranking as exploratory, not a significance test.
- This also explains the earlier app transcript: the fixed 6 s arm adds
  sentence-boundary errors and length inflation; the model still makes real
  semantic errors even with oracle boundaries.

## App-settings confirmation (int8) — default flipped to `smart-20 + rep/96`

Re-ran `fixed 6 s` vs `smart max 20 s` under the **actual local-app settings**:
pre-quantized `all_data_perchannel_int8.pt`, CPU, `min_hand_frac=0.25`,
`min_confidence=0.45`, `--flag-story-leaks`, `beams=4` (scoring with
`--abstain-mode keep` so stream metrics stay un-prefixed; abstained counts noted
separately). Added a third arm with anti-repetition and longer token budget for
20 s multi-sentence spans (`--no-repeat-ngram-size 3 --repetition-penalty 1.2
--max-new-tokens 96`).

| Arm | segs | abstained | stream B4 | stream B1 | stream WER | Tok-F1 | LenR | Time (5 vids) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `app_fixed6` (old default) | 106 | 2 | 13.87 | 43.98 | 112.30% | 56.58% | 1.448 | 245 s |
| `app_smart20` (`no_rep=0, rep=1.0, max=64`) | 33 | 0 | 19.69 | 54.56 | 85.30% | 58.08% | 1.078 | 230 s |
| **`app_smart20_rep96`** (`no_rep=3, rep=1.2, max=96`) | **33** | **1** | **20.62** | **59.53** | **81.34%** | **59.02%** | **1.014** | **215 s** |

Per-video `app_fixed6` → `app_smart20_rep96`:
- `DwlVtUKfv3s-5-rgb_front` (tennis): `B4 18.86 → 32.31`, `WER 94.8% → 59.3%`,
  `lenR 1.38 → 0.99` (`"working with your dog"`, `"seatbelt"`, and `"squat"`
  all gone).
- `Eh2AVkAQsxI-5-rgb_front` (hair): `B4 19.60 → 26.48`, `WER 85.0% → 68.4%`.
- `bb1Z5dw4N-s-8-rgb_front` (speaking): `B4 14.34 → 16.94`, `WER 120.5% → 69.2%`.
- `bUFsn9GQsCg-8-rgb_front` (feral cats): `B4 9.88 → 7.56`, `WER 91.0% → 84.1%`.
- `_7uBzSGPQis-5-rgb_front` (posture): `B4 3.76 → 7.04`, `WER 243.8% → 168.5%`.

Every single video improved in WER (`−7` to `−75` pts); overall
`app_smart20_rep96` gained **`+6.75` stream B4**, **`−31.0` pts stream WER**,
brought `length_ratio` from `1.448` to `1.014`, and ran **12% faster**.

**Decision:** flipped `scripts/local_app.py` defaults to `smart_segment=True`,
`max_seg_s=20.0`, `max_new_tokens=96`, `no_repeat_ngram_size=3`, and
`repetition_penalty=1.2` (users can still uncheck pause-based segmentation for
fixed 6 s). Artifacts: `D:\asl_data\h2s_seg_ab\app_confirm\`
(`app_confirm_scores.json`, `run_app_seg_confirm.py`, SRTs/JSONs). No
retraining is implied or started.
