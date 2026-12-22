# Confidence calibration and abstention on CSK — 2026-12-22

**Scope:** 156 real CSK `oracle_025` spans, MoGloss `all_data.pt` (CC-BY-NC-4.0),
beam-4 decoding, mean-token probability from the length-normalized sequence
score. This is a **post-hoc calibration** on the same 156 spans; it is not a
held-out threshold validation.

## Signals

- `mean_token_prob` is the exponentiated mean token log-probability from the
  beam score (`sequences_scores`), i.e. a geometric-mean token probability.
  Against per-span Token-F1 on the 156 CSK rows: **Pearson r = +0.683,
  Spearman ρ = +0.609**. Mean `p`: good spans (F1 ≥ 0.35, n=36) **0.594**; bad
  spans (F1 < 0.15, n=61) **0.421**; story-leak spans (n=10) **0.437**.
- **28/156 raw model outputs** had CSV-escaped quote artifacts such as
  `"The word ""echo"" I heard…"`. **10/10 known storybook leaks** (`said Mr.
  Wonka`, `said the little old lady`, etc.) occurred in quote-bearing outputs.
  The quote text is cleaned automatically (`clean_translation_text`); the story
  content itself is **not** removed by quote cleanup and needs a separate flag.
- Some **legitimate** outputs contain inner quotes, e.g.
  `The word "echo" I heard in English is a beautiful word.` (p=0.83, F1=0.90)
  and `"The theme is "All Day, All Night."`. Therefore generic
  `--flag-quote-leaks` should not be the default: after cleaning it is an
  audit/legacy flag, not a quality policy. The new **`--flag-story-leaks`**
  flags known storybook-leak phrases only.

## Precision/coverage sweep (story-leak filter on; quotes cleaned)

Every row below uses all 156 CSK spans as the reference; "kept" means spans
whose `mean_token_prob ≥ threshold` and that are not flagged as story leaks.
BLEU-4 on the full 156-span baseline is **4.39** (BLEU-1 18.55, WER 99.1%,
Tok-F1 21.8%).

| min `mean_token_prob` | Kept (coverage) | BLEU-4 | BLEU-1 | WER | Tok-F1 | Story leaks |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 (story filter only) | 146/156 (93.6%) | **4.66** | 19.11 | 97.2% | 22.5% | 0 |
| 0.40 | 108/156 (69.2%) | **5.74** | 21.51 | 90.7% | 26.8% | 0 |
| 0.45 | 86/156 (55.1%) | **6.40** | 22.33 | 88.5% | 29.0% | 0 |
| 0.50 | 60/156 (38.5%) | **8.71** | 26.94 | 85.3% | 33.9% | 0 |

The earlier generic `--flag-quote-leaks` sweep gave 74/156 at `min_c=0.45`
(BLEU-4 6.21) and 51/156 at `min_c=0.50` (BLEU-4 8.62): it over-suppressed
legitimate quoted outputs. The story-only policy keeps more spans at equal or
better precision.

## Interpretation and guardrails

- **Confidence is useful as a precision/coverage knob, not as a free BLEU
  gain.** The BLEU-4 numbers above are on the kept subset only; always report
  coverage and the full 156-span baseline alongside them. At 0.45, the system
  abstains on ~45% of spans.
- The threshold was chosen on these same 156 spans. Validate it on the 63
  How2Sign val spans and/or the full 2,342 test spans before making it a default.
- Default CLI behavior stays `--min-confidence 0`, no story filter; users opt
  into `--flag-story-leaks` and/or a threshold. Use `--abstain-mode omit` for a
  cleaner SRT, or `prefix` to show `[uncertain]`.
- The 10/10 story-leak observation is a strong clue: strip quote wrappers and
  add a story-leak guard, but do not equate every quoted phrase with
  hallucination. `has_story_leak` is a conservative known-phrase regex, not a
  general hallucination detector.
- Calibration JSON: `D:\asl_data\samples\csk_conf_results.json` (also on Drive
  at `gdrive:ASL_PROJECT_Colab/samples/csk_conf_results.json`).
