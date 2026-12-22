# MoGloss/How2Sign name-selection pilot

**Status (2026-12-22): shelved after null corrected seed-0 v2 retrain.**

*(Note: this pilot tested a specific proper-name clip-selection heuristic on
How2Sign; it is separate from adopting the published MoGloss `207`-d RTMPose
`MotionEncoder → Linear → T5-base` architecture in `mogloss_translator.py`.)*

This is a separate research track from the MediaPipe landmark → text pipeline
described in the top-level README. It uses the upstream
[MoGloss](https://github.com/hongrui16/MoGloss) implementation and the
How2Sign release to test whether selecting training clips that contain
name-like tokens improves proper-name recall in ASL → English translation.
It does not yet provide a working translator or a production checkpoint.

**Scope:** this is an external research status note, not a reproducible result.
The pilot's name-scoring code, manifest builder, predictions, checkpoints and
logs are not part of this repository; the numbers below cannot currently be
rerun from the repo. The active in-repo baseline is the How2Sign seq2seq path
in [README.md](../README.md).

## Setup

- **Data:** How2Sign setting A; 31,044 training clips and the official 2,343-clip
  test list. How2Sign is CC BY-NC 4.0, research use only.
- **Arms:** uniform selection and name-enriched selection, 9,872 training clips
  per arm, 2 epochs, batch size 48, 412 steps.
- **Model:** MoGloss motion encoder → linear → T5-base encoder-decoder,
  initialized from `youtube_asl_pretrain.pt`; trained/evaluated on NVIDIA T4
  GPUs.
- **Upstream revision:** MoGloss commit
  `4b5a13fef87d605f410c42748441ebd95970400d`.

No dataset, derived manifest, model checkpoint, or pilot code is committed to
this repository. Data must be obtained under its own license.

## Name-rule correction

The original heuristic treated any capitalized token after position 0 that
was not in a short stop list as a name. That incorrectly counted contractions:
in seed 0, `I'm` alone was 245 of 563 uniform-arm "extra names" and 485 of 868
name-enriched-arm "extra names". "Matches" were affected too: the test set's
707 "name tokens" included 168 contractions; matched tokens fell from 76 to 29
in the uniform arm and from 104 to 40 in the name-enriched arm after removing
them.

The corrected rule additionally excludes any token containing an apostrophe
(`'` or `’`). Both the scoring code and the manifest builder use the same
corrected rule. The old 3-seed numbers are **superseded and should not be
interpreted as a precision/hallucination result**.

Because the manifest builder had the same bug, the original name-enriched arm
selected 4,225 "name-bearing" training clips, of which 1,512 were
contraction-only. The corrected manifests have:

| | Uniform | Name-enriched |
|---|---:|---:|
| Clips | 9,872 | 9,872 |
| Clean-name-bearing clips | 902 | 2,713 |
| Clean name tokens | 1,849 | 5,614 |
| Control clips | — | 7,159 |

The official test set has 2,343 clips, 231 clean-name-bearing, and 539 clean
name tokens.

## Corrected seed-0 result (rescoring the old model)

Before retraining, the **old seed-0 checkpoints** were rescored with the
corrected metric. These are diagnostic numbers, not a clean retrained result:

| Metric | Uniform | Name-enriched | Difference |
|---|---:|---:|---:|
| Name-token recall | 5.38% (29/539) | 7.42% (40/539) | **+2.04 pp** |
| Extra name tokens | 229 | 295 | **+66** |
| Name-token precision | 11.24% | 11.94% | **+0.70 pp** |

Paired bootstrap over 2,000 clip resamples: recall difference **+2.04 pp
(95% CI +0.58 to +3.73)**, extra tokens **+66 (+28 to +107)**, precision
**+0.70 pp (−2.02 to +3.69)**. McNemar on matched name tokens: 13 vs 2,
p = 0.0074.

The original seed-0 headline (before the correction) was recall 10.75% →
14.71%, extra tokens 563 → 868, precision 11.89% → 10.70%. Those values are
kept only to explain the correction; do not cite them as the pilot result.

Seed-1/2 prediction TSVs were not retained, so corrected rescoring of those
old models is pending. The corrected seed-0 *name-enriched* retrain reached
step 205 of 412 and has a resumable checkpoint on disk; it has not been
evaluated. The uniform arms and the original name arms were trained on the old
manifest and are not a clean test of the corrected rule.

## Final corrected seed-0 v2 retrain result (null — pilot shelved)

The corrected seed-0 name-enriched v2 retrain finished all 412 steps and was
evaluated on the official 2,343-clip test set with the corrected metric:

| Metric | Uniform | Name-enriched (v2) | Difference |
|---|---:|---:|---:|
| Name-token recall | 5.38% (29/539) | 6.68% (36/539) | +1.30 pp |
| Extra name tokens | 229 | 327 | **+98** |
| Name-token precision | 11.24% | 9.92% | −1.32 pp |

- Paired bootstrap: recall `+1.30 pp` (95% CI `[−0.39, 3.09]`), extra tokens
  CI `[61, 141]`, precision CI `[−4.49, 1.79]`.
- McNemar on matched name tokens: `p = 0.143` (not significant).
- Overall translation score from `scores.json`: BLEU-4 `6.52`.

**Decision:** This name-selection heuristic significantly increased extra
hallucinated name tokens without statistically significant recall or precision
gains, so the pilot is **shelved**. Do not revive it without a new hypothesis.

## Limitations

- This is a 2-epoch compute-bounded pilot, not a comparison to published
  ASL → English translation results.
- The apostrophe fix repairs the clearest error in the name heuristic; it is
  still a heuristic, not gold named-entity annotation, and capitalized
  non-names can still be counted.
- Results are from the upstream MoGloss pipeline, not the MediaPipe landmark
  pipeline in this repository.
