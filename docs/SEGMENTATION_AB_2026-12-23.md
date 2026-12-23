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

## App-default decision — not flipped yet

The A/B deliberately used the **oracle decode** and disabled abstention to
isolate segmentation. `scripts/local_app.py` currently uses int8, no-repeat 0 /
rep 1.0, `min_hand_frac=0.25`, and `min_confidence=0.45`. Those differences
could change the ranking, so I have **not** changed the app default from fixed
6 s. **Next check:** run just fixed-6 and smart-20 under the app's actual
settings (int8 prequantized checkpoint + confidence gating) and flip the app
default only if smart-20 still wins. No retraining is implied or started by
this A/B.
