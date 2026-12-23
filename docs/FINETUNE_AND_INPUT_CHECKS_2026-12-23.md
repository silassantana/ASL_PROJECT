# Quick model-lever checks before training — 2026-12-23

Two cheap gates run locally on CPU (no Colab units) before committing to a
multi-hour fine-tune. Full artifacts: `D:\asl_data\check_model_levers\`.

## Check 1 — `finetune_how2sign.pt` (published specialist weight)

Downloaded `weights/mogloss/setting_a/translation/mmm_joint/finetune_how2sign.pt`
from the **dataset** repo `HenryH101/MoGloss` (1,706,162,379 bytes; SHA-256
`193ef48714dd9cec81ee0287e8351bafa31c1af13356d11d85a29089fc2a2ca6`) to
`D:\asl_checkpoints\mogloss\`. Both checkpoints evaluated with cached RTMPose
features, oracle reference spans, fp32, 4 beams, max 64, `no_repeat=3`,
`rep=1.2`; H2S 5-val `min_hand_frac=0.0` (63 spans), CSK `min_hand_frac=0.25`
(156 spans).

| Gate | all_data | finetune_how2sign | delta |
|---|---:|---:|---:|
| H2S 5-val span B4 | 17.96 | **18.97** | +1.01 |
| H2S 5-val stream B4 | 19.72 | **21.35** | +1.63 |
| H2S 5-val stream WER | 72.75% | **69.94%** | −2.81 pp |
| H2S 5-val stream Tok-F1 | 59.11% | **60.89%** | +1.78 pp |
| CSK 156 span B4 | **4.39** | 3.59 | −0.80 |
| CSK 156 stream B4 | **9.34** | 8.15 | −1.19 |
| CSK 156 stream WER | **87.00%** | 96.80% | +9.80 pp |
| CSK 156 stream Tok-F1 | **44.70%** | 44.27% | −0.43 pp |
| CSK unique outputs | **156/156** | 153/156 | −3 |

**Verdict:** confirms the specialist-forgetting trap. It buys a small in-domain
gain and loses noticeably out-of-domain (WER +13.2 pts per-span, +9.8 stream).
Do **not** adopt it as the general model; keep `all_data.pt`.

## Check 2 — 12 fps/360p vs 720p and 24 fps on DwlVtUKfv3s

Same 76 s tennis clip, same 7 oracle reference spans, same `all_data.pt` fp32,
same decoder; only the input pixels/frame rate change. The raw clip is
1280×720 @ 24 fps. The original 12 fps/360p features are the cached A/B
features; 720p features were extracted for this check.

| Arm | span B4 | stream B4 | stream WER | stream Tok-F1 | length ratio |
|---|---:|---:|---:|---:|---:|
| 12 fps / 360p (baseline) | **29.47** | 30.50 | **54.07%** | 71.01% | 0.911 |
| 12 fps / 720p | 27.55 | 28.82 | 53.33% | **73.13%** | 0.889 |
| 24 fps / 720p | 29.71 | **33.18** | 55.56% | 69.63% | 0.926 |

**Verdict:** no consistent gain. Resolution alone slightly hurts B4;
24 fps/720p raises stream B4 but also raises WER and lowers tok-F1; several
specific errors persist or change into new ones ("dribble", "reeking"). This is
one clip / 7 spans, and 24 fps is out-of-distribution to a model trained at
12 fps. Not worth adopting or spending on before broader evidence.

## Arch GPU confirmation

After the arch NVIDIA driver was restored, both checks were rerun on the 940MX
(PyTorch 2.6.0+cu126, CUDA true) with the same features and decoder. The
ordering is unchanged; exact metrics shift slightly from CPU/GPU numerics.
Arch artifacts: `/home/silass/asl_data/check_model_levers_gpu/gpu_results.json`
(copy in `D:\asl_data\check_model_levers\gpu_results.json`).

| Arm | span B4 | stream B4 | stream WER |
|---|---:|---:|---:|
| H2S 5-val all_data | 17.96 | 19.60 | 71.76% |
| H2S 5-val finetune_how2sign | **18.78** | **21.14** | **69.53%** |
| CSK 156 all_data | **4.38** | **8.95** | **86.75%** |
| CSK 156 finetune_how2sign | 3.40 | 7.81 | 96.15% |
| Dwl 12 fps/360p | **29.47** | 30.48 | **53.33%** |
| Dwl 12 fps/720p | 28.54 | 29.99 | 53.33% |
| Dwl 24 fps/720p | 29.71 | **33.19** | 55.56% |

The GPU rerun confirms: pure How2Sign fine-tuning loses too much CSK, and more
pixels/fps does not give a consistent gain. Keep `all_data.pt`.

**Next:** multi-domain continued training / LoRA on `all_data.pt` with
YouTube-ASL + STEM + How2Sign mixed, then evaluate both How2Sign and CSK. The two
cheap levers (pure in-domain fine-tune, more pixels/fps) do not pass the gate;
richer inputs or semantic RL remain later options, not the first move.
