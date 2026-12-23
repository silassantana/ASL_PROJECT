# CPU quantization gate — MoGloss all_data.pt (2026-12-22)

**Question:** can the strongest free translator, MoGloss `all_data.pt`
(CC-BY-NC-4.0, 1.59 GB), run acceptably on a CPU with quantization, preserving
quality and pose grounding? **Answer: yes, per-channel dynamic int8 is viable;
per-tensor dynamic int8 is not.**

## Setup

- Machine: Windows desktop, 4 PyTorch CPU threads (8 logical cores), PyTorch
  `2.16.0+cpu`, transformers `5.27.1`.
- Checkpoint: `D:\asl_checkpoints\mogloss\weights\mogloss\setting_b\translation\mmm_joint\all_data.pt`.
- Data: `h2s_test_only_256.h5` — the 2,342 How2Sign Setting-B test clips, 207-d
  RTMPose features capped at 256 frames.
- Decoding matches the MoGloss How2Sign test run: beam 4, `max_new_tokens=64`,
  `no_repeat_ngram_size=0`, `repetition_penalty=1.0`, no quote cleanup.
- Quantization: `torch.ao.quantization.quantize_dynamic(...,
  {nn.Linear: per_channel_dynamic_qconfig})` for all 227 Linear modules.
- **Important fix:** quantized Linear exposes `.weight` as a method, tripping
  `nn.MultiheadAttention`'s fast-path probes in MoGloss's MotionEncoder. The
  quantized runs disable that fast path
  (`torch.backends.mha.set_fastpath_enabled(False)`); otherwise they crash.
- Comparison subsets are duration-stratified (one clip per duration quantile);
  all scripts/results are under `D:\asl_data\`:
  `mogloss_cpu_quant_gate*.py`, `mogloss_cpu_timing.py`, and the JSON outputs.

## Results

### 100-clip quality/speed gate (durations 4–256 frames, mean 79)

| | fp32 | per-channel int8 |
|---|---:|---:|
| Norm BLEU-4 | 12.75 | **11.31** |
| Norm BLEU-1 | 29.98 | 29.32 |
| WER | 98.0% | 98.2% |
| mean s/clip (one pass) | 3.15 | 2.89 |

Paired bootstrap over the 100 clips: B4 difference **−1.43**, 95% CI
**[−3.11, +0.02]** — suggestive of a small loss, not statistically resolved.
(Do not compare this 100-clip subset B4 to the 2,342-clip full-test 11.16.)

An alternating-order timing test (12 stratified clips, lengths 12–233 frames,
two rounds each, both models loaded) is the reliable speed measurement:

| | fp32 | per-channel int8 |
|---|---:|---:|
| mean s/clip | 4.25 | **2.46** |
| median s/clip | 3.61 | **2.14** |
| speed-up | — | **1.68–1.73×** |

Memory: fp32 RSS after run 2.26 GB; per-channel int8 **1.35 GB**. Peak during
load/quantize is ~4.4 GB because both fp32 and quantized models coexist.
Load time 12–47 s (cache dependent); dynamic quantization takes 12–14 s.
The earlier non-alternating 100-clip timing showed only 1.09×; CPU noise or
thermal drift dominated, so the alternating test is the one to quote.

### Grounding still holds (30 stratified clips)

| Ablation | fp32 B4 | per-channel int8 B4 |
|---|---:|---:|
| `none` (real) | 15.97 | **15.93** |
| `shuffle` | 1.60 | 1.60 |
| `zero` | 0.56 | 0.79 |

So the quantized model still relies on real pose order; it is not an
input-blind language prior.

### Per-tensor int8 is not acceptable

On 20 clips: fp32 B4 9.67 → default per-tensor int8 **5.76** (B1 25.90→22.22,
WER 102.8→117.9), speed 3.07→2.02 s/clip. Use **per-channel** weight
quantization, not the default.

## Verdict and next checks

- **Pass with a measured quality cost:** per-channel dynamic int8 reduces RSS
  ~40%, runs ~1.7× faster on the alternating benchmark, and preserves
  None≫shuffle≈zero grounding. Full H2S test: B4 10.57 vs fp32 11.16 (Δ −0.58,
  95% CI −0.89..−0.30); CSK: 4.18 vs 4.39. That is a real but modest cost, not
  identity.
- **Gate now complete:** full 2,342-clip H2S test and CSK 156 spans done; a
  pre-quantized checkpoint (0.74 GB) removes repeated conversion. Remaining:
  a true laptop benchmark and community evaluation.
- Keep fp32 as the quality reference; use per-channel int8 as the CPU /
  memory-constrained option. All MoGloss-derived weights remain CC-BY-NC-4.0
  (Track A, non-commercial).
- `torch.ao.quantization.quantize_dynamic` is deprecated in this PyTorch build
  (migrate to torchao for long-term code); it works here but pin the environment.

## Follow-up: API integration, CSK, selective int8, and beams

### Integration

- `quantize_mogloss_translator(model, scope="all"|"encoder"|"t5")` implements
  per-channel dynamic int8 and sets an internal `_quantized_encoder` flag.
- `load_mogloss_translator(..., quantize=True)` is the opt-in path; **fp32 is
  still the default**. `--cpu-quantize` exposes it in
  `scripts/translate_long_video.py`.
- The MHA fast-path disable is now a **scoped context manager** around the
  encoder forward only, restoring the previous process setting afterwards.
- `save_quantized_mogloss_translator` / `load_quantized_mogloss_translator`
  round-trip a pre-quantized model. The saved per-channel int8 artifact is
  `D:\asl_checkpoints\mogloss_cpu_int8\all_data_perchannel_int8.pt` (**0.74 GB**,
  vs 1.59 GB fp32 checkpoint). Reload took **4.1 s**, RSS **1.52 GB**, and
  generation worked without the fp32 model. It is a pickled model: trusted
  local files only. The tokenizer is loaded by T5 name unless supplied.
- Unit test added for quantized CPU inference, fast-path restoration and
  save/load round-trip. **Full test suite: 100 passed**; ruff clean.

### CSK 156 spans (the out-of-domain benchmark), beam 4

Matched decoding: `max_new_tokens=64`, `no_repeat_ngram_size=3`,
`repetition_penalty=1.2`, clean quotes, same `times` slicing as the saved fp32
reference (first three spans reproduced the fp32 text exactly).

| | fp32 | per-channel int8 |
|---|---:|---:|
| Norm BLEU-4 | **4.39** | 4.18 |
| Norm BLEU-1 | 18.55 | **19.79** |
| WER | **99.1%** | 100.4% |
| unique | 156 | 156 |

Grounding on CSK (all 156 spans):

| Ablation | fp32 B4 | per-channel int8 B4 |
|---|---:|---:|
| none | 4.39 | **4.18** |
| shuffle | 0.47 | 0.29 |
| zero | 0.37 | 0.35 |

The MoGloss advantage over Uni-Sign on CSK survives quantization: int8 loses
only 0.21 B4 and retains strong none ≫ shuffle/zero ordering.

### Selective int8 on the 30-clip H2S subset

All 30-clip fp32 runs gave B4 15.97; per-channel int8:

| Quantized part | B4 | RSS after run |
|---|---:|---:|
| full model | 15.93 | 1.24 GB |
| T5 only (MotionEncoder fp32) | 17.13 | 2.48 GB |
| MotionEncoder only (T5 fp32) | 16.90 | 2.16 GB |

No single slice explains a quality loss; differences are within subset noise.
Full per-channel remains the best memory/speed choice (`lm_head` alone was not
tested separately). Selective runs were sequential and not used for timing.

### Beam sweep — pre-quantized int8, 20 H2S test clips

| beams | B4 | B1 | WER | mean s | median s |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.60 | 28.32 | 102.6% | **1.82** | 1.90 |
| 2 | 8.59 | 28.91 | 100.9% | 1.83 | 1.90 |
| 4 | **9.98** | 27.47 | 100.0% | 2.41 | 2.01 |

Beam 1 is ~25% faster than beam 4 with a modest B4 drop on this subset; beam 2
did not improve. Keep beam 4 as the quality default until the full-test result.

### Full H2S test — 2,342 clips, beam 4 (completed 2026-12-23)

Matched decoding: `max_new_tokens=64`, `no_repeat_ngram_size=0`,
`repetition_penalty=1.0`, no quote cleanup. All 2,342 clips are present in both
runs; references match.

| | fp32 | per-channel int8 |
|---|---:|---:|
| Norm BLEU-4 | **11.16** | 10.57 |
| Norm BLEU-1 | **30.40** | 30.01 |
| WER | **96.64%** | 97.52% |
| unique | 2,254 | 2,266 |

Paired clip bootstrap (1,000 resamples, seed 42): mean B4 difference
**−0.58**, 95% CI **−0.89..−0.30**. The small quality cost is statistically
real; this supersedes the inconclusive 100-clip subset CI. int8 remains a good
opt-in CPU / memory-constrained mode, while fp32 remains the quality default.

Artifacts: `D:\asl_data\mogloss_full_test_int8.json` (and `.jsonl`),
`D:\asl_data\mogloss_full_test_int8_bootstrap.json`,
`D:\asl_data\mogloss_full_test_quant_eval.py`,
`D:\asl_data\mogloss_full_test_bootstrap.py`.

### Trust record for the pre-quantized checkpoint

- File: `D:\asl_checkpoints\mogloss_cpu_int8\all_data_perchannel_int8.pt`
  (0.74 GB). Sidecar: `all_data_perchannel_int8.pt.sha256` next to it and on
  Drive at `ASL_PROJECT_Colab/mogloss_cpu_quantization_2026-12-22/`.
- **SHA-256:** `24d0d2e8526ba2f38ae34fe7f2f2a4a276b995fc8255e29c9ac7df0e167f2f23`
- The pre-quantized artifact is a pickled full `nn.Module` and is loaded with
  `torch.load(weights_only=False)`. **Only load trusted copies**, and verify
  the hash before loading any shared/downloaded copy:
  `Get-FileHash -Algorithm SHA256 <path>`.
- Load weights remain MoGloss CC-BY-NC-4.0 (Track A, non-commercial); the
  pickled wrapper does not change the upstream license.

### Full-test reliability snapshot — int8, 2,342 clips

Read-only analysis of the saved int8 full-test predictions (no new inference).
`mean_token_prob` is available in this run; fp32 full-test confidence was not
recorded, so this table is int8-only. Thresholds were already chosen on CSK and
validated on the 63-span val set; this is a post-hoc full-test check.

| `mean_token_prob` ≥ | kept (coverage) | B4 | B1 | WER | quote artifacts |
|---:|---:|---:|---:|---:|---:|
| 0 (all) | 2342/2342 (100%) | 10.57 | 30.01 | 97.5% | 13 |
| 0.40 | 2252/2342 (96.2%) | 10.73 | 30.38 | 97.1% | 13 |
| **0.45** | **2044/2342 (87.3%)** | **11.23** | 31.41 | 95.8% | 10 |
| 0.50 | 1732/2342 (74.0%) | 12.26 | 33.29 | 93.4% | 5 |
| 0.60 | 896/2342 (38.3%) | 17.21 | 39.96 | 83.9% | 3 |

Failure-mode counts (raw outputs, no quote cleanup): int8 13 quote artifacts /
0 story leaks / 0 empty / 2,269 unique raw outputs; fp32 14 / 0 / 0 / 2,256.
The known story-leak problem is a CSK/domain phenomenon in these runs, not a
H2S-test failure mode. The threshold remains opt-in; `p≥0.45` costs 12.7%
coverage in-domain while raising B4 by 0.66.
