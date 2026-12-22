# Uni-Sign vs MoGloss head-to-head — 2026-12-22

**Decision:** keep `HenryH101/MoGloss` `all_data.pt` as the primary base for the free
community translator. Do **not** switch to Uni-Sign.

Uni-Sign is the stronger **in-domain** How2Sign model, but it degrades much more
on the out-of-domain CSK walkthrough. Neither result is a reason to use the
commercial-data pipeline; Track A remains strictly non-commercial research.

## 1. In-domain: How2Sign test, common 2,342 IDs

Compared Uni-Sign's released How2Sign pose-only test predictions
(`ZechengLi19/Uni-Sign/out/eval_how2sign_pose_only/test_tmp_pres.txt`, 2,349
samples) with the saved MoGloss `all_data.pt` test run. The common set is 2,342
IDs. All 2,342 references are identical after `asl_metrics.normalize_text(…)`;
the 7 Uni-Sign-only samples were excluded from both sides.

| Model | Norm BLEU-4 | Norm BLEU-1 | WER | sacreBLEU-13a |
|---|---:|---:|---:|---:|
| **Uni-Sign pose-only** | **14.95** | **37.81** | **82.42%** | **14.51** |
| MoGloss `all_data.pt` | 11.16 | 30.40 | 96.64% | 10.38 |

This reproduces the published direction of the comparison on exactly the same
2,342 samples. Uni-Sign wins in-domain by 3.79 normalized BLEU-4.

## 2. Out-of-domain: 23.4-min CSK walkthrough, 156 oracle_025 spans

The same cached 12-fps 133-point RTMPose keypoints (`christine_sun_kim_rtm_full.npz`)
and the same 156 `oracle_025` subtitle spans used for the MoGloss CSK benchmark
were fed to Uni-Sign's `how2sign_pose_only_slt.pth`. Uni-Sign's official
`load_part_kp` normalization was used (body crop/scale, wrist-relative hands,
nose-relative face). Input was bfloat16 on a Colab T4.

Decoding was matched to the MoGloss CSK oracle evaluation:
`num_beams=4`, `max_new_tokens=64`, `no_repeat_ngram_size=3`,
`repetition_penalty=1.2` (the defaults of `scripts/eval_video_vs_subtitles.py`).
The model's own `online_inference.py` default is 100 tokens with no repetition
controls; an initial Uni-Sign pass with those settings scored 2.05 B4 / 114.5%
WER, so the matched-decoding run below is the one used for the comparison.

| Model (matched decoding) | BLEU-4 | BLEU-1 | WER | Tok-F1 | Stream B4 | Stream WER |
|---|---:|---:|---:|---:|---:|---:|
| **Uni-Sign** | 1.96 | 14.91 | 101.9% | 17.1% | 5.87 | 90.1% |
| **MoGloss `all_data.pt`** | **4.39** | **18.55** | **99.1%** | **21.8%** | **9.34** | **87.0%** |

Uni-Sign's CSK grounding control is still real (same 156 spans):

| Visual input | Uni-Sign BLEU-4 | Uni-Sign Stream B4 |
|---|---:|---:|
| real (`none`) | 1.96 | 5.87 |
| shuffle | 0.51 | 4.06 |
| zero | 0.28 | 0.47 |

and `155/156` unique predictions in real mode vs 16/156 when zeroed.

## Interpretation

- Uni-Sign is an **in-domain specialist** on How2Sign test; MoGloss generalizes
  much better to an unseen long-form signing video (CSK). The direction flips
  between the two evaluations.
- The unified CSK harness gives MoGloss the base slot by default: it is the
  current strongest general-purpose base and the best out-of-domain result we
  have. Uni-Sign remains an option for an in-domain adapter/ensemble or as a
  teacher, not the primary community translator.
- Caveats: the CSK comparison uses the shared 12-fps RTMPose cache, not each
  model's ideal frame rate; 156 spans are fewer than the 2,342 test clips;
  references are YouTube auto-captions; both models are CC-BY-NC-4.0 research
  artifacts, not production weights. Absolute in-domain and out-of-domain
  BLEU values are not comparable to one another.

## Artifacts

- Windows: `D:\asl_data\samples\unisign_csk_predictions_antirep.json` (matched
  decoding; all 156 rows), `unisign_csk_predictions.json` (initial Unicode
  run), scratch adapter `D:\asl_data\unisign_csk_eval.py`.
- Upstream source: `D:\asl_data\uni_sign_src` (git clone), checkpoint under
  `/content/unisign_weights/how2sign_pose_only_slt.pth` in the ephemeral Colab
  session (the session is stopped).
- MoGloss CSK baseline: `D:\asl_data\samples\eval_csk_ablation\oracle_025\summary.json`.
- Head-to-head comparison commands/scores were produced from the saved JSONs on
  2026-12-22; seed for Uni-Sign shuffle was `42 + span_index`.
