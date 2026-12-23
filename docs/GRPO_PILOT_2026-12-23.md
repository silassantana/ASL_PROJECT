# Bounded multi-domain GRPO pilot on Colab T4 — 2026-12-23

**Status:** completed, T4 sessions stopped, no active Colab session.
The val-set signal did **not** survive the full H2S test; this does **not**
change the app default.

## Setup

- Base: MoGloss `all_data.pt` fp32, frozen; LoRA `r=8, α=16`, targets T5
  `q`/`v`, **884,736 trainable params**.
- 200 optimizer steps total: 100 from scratch (seed 42), then 100 from the
  step-100 adapter (seed 142, fresh prompt order). One H2S prompt + one YT prompt
  per step; K=4 samples/prompt; `top_p=0.95`, temperature 1.0,
  **`max_new_tokens=64`** (smoke used 32).
- Reward: `0.65·MiniLM cosine + 0.25·BLEU01 + 0.10·(1−repeat)`; KL against the
  frozen base with weight **0.02**; AdamW lr 1e-4.
- Eval: H2S 5-val (63 spans), YT-val stratified 100 of 572 (sorted by feature
  length, evenly spaced; keys saved), CSK 156 oracle spans. Beam 4, max 64,
  no-repeat 3, rep 1.2. Step0/50/100 measured on T4; step150/200 re-measured on
  arch 940MX after the T4 was stopped (few-point device difference expected).

## Checkpoint table

B4 is normalized BLEU-4; percentages are WER. `lenR` is predicted/reference
word ratio (H2S / YT / CSK). `KL` = mean over the last 50 training steps of
token-normalized `log pθ − log p_ref`, averaged over the two domains.

| step | H2S B4 | H2S WER | YT B4 | YT WER | CSK B4 | CSK WER | lenR H2S/YT/CSK | mean KL |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 17.959 | 74.48% | 18.270 | 78.57% | 4.388 | 99.31% | 0.961 / 0.993 / 0.794 | 0 |
| 50 | 17.959 | 74.48% | 18.279 | 79.05% | 4.342 | 98.87% | 0.960 / 1.003 / 0.785 | 0.00012 |
| 100 | 17.938 | 74.81% | 18.303 | 78.89% | 4.430 | 99.06% | 0.964 / 0.996 / 0.790 | 0.00033 |
| 150 | 18.254 | 74.24% | 18.303 | 79.05% | 4.468 | 99.24% | 0.957 / 1.000 / 0.798 | 0.00060 |
| **200** | **18.359** | **73.58%** | **18.542** | 78.89% | **4.474** | 99.31% | 0.954 / 1.001 / 0.809 | 0.00107 |

- Step200 is the best checkpoint on B4 in all three sets: **+0.40 B4** and
  **−0.90 pp WER** on H2S 5-val; **+0.085 B4** and WER unchanged on CSK 156;
  **+0.27 B4** but **+0.32 pp WER** on YT-val100. The CSK gain is small and close
  to the T4/940MX device difference; YT WER slips slightly. Do not over-read it.
- No collapse: length ratios stay near 1; KL is tiny and grows slowly; no
  length explosion or empty-output mode. Training reward was noisy rather than
  monotonic (e.g. YT mean reward roughly 0.50→0.64 over the 200 steps); sampled
  generations are in `train.jsonl` for inspection.

## Grounding ablations — step200 adapter

| Set | none | shuffle | zero |
|---|---:|---:|---:|
| H2S 5-val (63) | **18.36** | 2.12 | 0.82 |
| YT-val100 | **18.54** | 1.96 | 0.35 |
| CSK 156 | **4.47** | 0.47 | 0.35 |

The ordering `none > shuffle > zero` survives training on all three sets.

## Full H2S test gate (step200) — FAILED

All 2,342 official test clips, the same H5 test features, fp32 weights with
`bfloat16` autocast, beam 4, max 64, no repetition penalty. Baseline is the
frozen `all_data` fp32 prediction file used for the 11.16 benchmark; the
adapter used the step200 nested `trained/` adapter.

| System | B4 | WER |
|---|---:|---:|
| all_data fp32 baseline | **11.156** | **96.64%** |
| step200 LoRA adapter | 10.916 | 97.39% |
| delta | **−0.240** | **+0.76 pp** |

Paired bootstrap over 2,342 clips (1,000 resamples, seed 42): mean ΔB4
**−0.238**, 95% CI **[−0.444, −0.031]**, p(Δ > 0) = **0.01**. The val-set
gain was small-sample noise, not a general improvement. **Do not promote
step200 and do not launch the 600–800 step continuation.** T4 stopped.

## Execution notes

- During the continuation, PEFT saved the trained second adapter in a nested
  `trained/` directory while the root held the initial adapter. The first
  T4 evaluation of step150/200 hit the root and returned exactly step0; the
  reported step150/200 numbers come from evaluating the nested `trained`
  adapter on arch. (This is a loader/path lesson, not a data issue.)
- T4 training times: 100-step run **610.3 s** + continuation **523.1 s**;
  baseline/checkpoint evals and ablations add a few more minutes. The T4 was
  stopped after arch completed the nested evaluations; no active sessions remain.
  I did not capture a live compute-unit billing readout.
- Best adapter artifacts: `grpo_pilot_results/run100b/ckpt_last/trained`
  (local `D:\asl_data\grpo_pilot_2026-12-23\run100b\ckpt_last\trained`).
  Raw metrics/logs/adapters: that same folder and
  `gdrive:ASL_PROJECT_Colab/grpo_pilot_2026-12-23/`.

## Verdict

The validation-set gains (step200: H2S +0.40 B4, CSK +0.085, YT +0.27) did not
generalize: the full 2,342-clip test is significantly negative on B4 and
0.76 pp worse on WER. Grounding survives, so the adapter is not chaotic, but
it is not better. Keep `all_data.pt` as the app default; do not spend the
continuation budget. Any future GRPO attempt needs stronger validation and a
different reward/optimization hypothesis rather than simply more steps.

## Follow-up: paired `all-MiniLM-L6-v2` semantic cosine check (arch 940MX, 45.1 s)

Checked whether `step200` traded BLEU-4 for its primary semantic reward across
all `2,342/2,342` official How2Sign test clips (`0` reference mismatches,
`1,723/2,342` identical predictions, `5,000` bootstrap resamples, seed `42`):

| Metric | `all_data.pt` base | GRPO `step200` | Delta / CI |
|---|---:|---:|---|
| `all-MiniLM-L6-v2` cosine | **0.36281** | 0.36255 | **−0.00026** (`[−0.00238, +0.00189]`, `p(Δ>0)=0.40`) |
| Wins / losses / ties | 313 | 305 | 1,724 ties |
| `3×` repeat loops | **14** | 17 | +3 |
| Length ratio | 1.0411 | 1.0346 | flat |
| Unique predictions | 2,256 | 2,256 | identical |

GRPO `step200` did **not** improve even its own primary semantic reward on the
full test set. Artifact: `arch:/home/silass/asl_data/minilm_check/result.json`.
GRPO on `all_data.pt` with this reward is cleanly closed.
