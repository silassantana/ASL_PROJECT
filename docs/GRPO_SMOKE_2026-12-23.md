# GRPO / semantic-reward LoRA smoke — 2026-12-23

Status: **smoke only**, on arch's 940MX (CUDA). No T4 spend and no quality claim.
Goal: verify the reward, rollout, LoRA, optimizer and adapter paths before
building a multi-domain GRPO pilot.

- Base: `all_data.pt` fp32; PEFT LoRA `r=8, alpha=16, target_modules=["q","v"]`
  (884,736 trainable params); base weights frozen.
- Reward (0–1): `0.65 * all-MiniLM-L6-v2 cosine + 0.25 * sentence-BLEU +
  0.10 * (1 - repeated 4/2-gram fraction)`.
- Prompt mix: one H2S train prompt + one YouTube-ASL train prompt per step; K=4
  samples per prompt (`top_p=0.95`, temperature 1.0, max 32 new tokens);
  GRPO advantages normalized within each group; KL against the frozen base
  (0.02 weight) at initialization.
- Run: 28.4 s on arch, `grpo_smoke.py` and results in `D:\asl_data\`
  (`grpo_smoke_results.json`, `grpo_smoke_arch.log`); arch copy
  `/home/silass/asl_data/grpo_smoke.py`.

## Reward sanity — held-out H2S 5-val (63 references)

Predictions are the existing `all_data` val run under the three visual
ablations. Mean reward:

| Arm | reward | semantic | BLEU/100 | zero-repeat |
|---|---:|---:|---:|---:|
| none (real features) | **0.505** | 0.563 | 0.155 | 1.000 |
| shuffle | 0.304 | 0.300 | 0.035 | 0.9996 |
| zero | 0.182 | 0.113 | 0.032 | 1.000 |
| reference self | **0.99997** | — | — | — |

Reward ordering is `reference > none > shuffle > zero` — the same order as the
old B4/WER ablation. Semantic similarity alone also separates the arms.

## One YT-val example

Reference: *"My family was connected to a synagogue for the deaf."*

| Arm | generated text | reward |
|---|---|---:|
| real | *It's a closed synagogue.* | **0.482** |
| shuffle | *What's the name of the room for the door?* | 0.208 |
| zero | *I'm going to show you a picture of the sand…* | 0.079 |

Again `real > shuffle > zero`; the real output is still wrong in detail
(it misses family/deaf), which is expected at this stage.

## One GRPO + KL step

- H2S group rewards `[0.661, 0.629, 0.567, 0.485]`, mean 0.586, std 0.067;
  samples include *"It's like a river that flows with the breath so the movement
  follows the breath."*
- YT group rewards `[0.193, 0.100, 0.231, 0.281]`, mean 0.201, std 0.066; YT
  rollouts are still poor (all unrelated to the reference).
- Total loss `−0.287`, grad norm `0.930`, **all gradients finite**, parameter
  delta² `0.00442` — the step actually changed LoRA weights.
- KL is 0 at initialization as expected (LoRA B=0 = base policy).
- Adapter saved: `adapter_config.json` + `adapter_model.safetensors`; reload
  via PEFT succeeded (`reload_ok: true`).

**Verdict:** the mechanics are clean enough to design the T4 pilot, but this is
not evidence of improved translations. Next: a bounded multi-domain pilot with
frequent checkpoints and dual H2S/CSK gates; do not use this one-step adapter.
