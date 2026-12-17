# Results

> **Scope:** this page covers the MediaPipe landmark → text pipeline. A separate
> MoGloss/How2Sign name-selection research pilot is described in
> [docs/MOGLOSS_NAME_PILOT.md](docs/MOGLOSS_NAME_PILOT.md). Its numbers are not
> a benchmark and are not part of the claims below.

## No reproducible benchmark yet.

This is deliberate, not modesty. There is currently **no trained
landmark → text model and no benchmark number that a stranger can reproduce
from this repository**. The only reproducible number today is the CPU smoke
test below, which is a plumbing check on synthetic data — not a translation
result.

A reviewer should treat every other number in this repository as historical.

## Why there is no benchmark

- **No data is included.** YouTube-ASL has to be re-scraped from YouTube (hours
  to days, rate-limited, some videos gone); How2Sign requires accepting its
  research-only terms; ASL Citizen requires requesting the dataset from
  Microsoft. See [THIRD_PARTY.md](THIRD_PARTY.md).
- **No checkpoints were retained.** Pre-revival checkpoints lived on a private
  Modal volume (`asl-training-data`) and the feature H5 files on a private
  Hugging Face dataset. Neither is available to anyone else.
- **No test split was ever evaluated.** The old training code loads only
  `train` and `val` splits. All reported numbers were validation numbers.
- **Metrics were printed, not saved.** There are no JSON/CSV logs, run
  directories, W&B/MLflow records, or seeds tied to any reported number.
- **The historical metrics disagree.** 2.36, 2.52, 2.63, and 2.78 all appear as
  "best BLEU" in different pre-revival docs, with no run IDs or configs tying
  them together.

So the honest statement is: no successful measured result exists here that can
be independently checked. The value in the repository is the pipeline, the
diagnostics, and the failure analysis in
[docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md).

## Historical results (not reproducible)

These were reported in the old README and pre-revival notes. They are kept for
context only. None has a retained artifact, and all were computed on a
validation split.

| Attempt | Pipeline | Reported metric (historical) | Reproducible |
|---|---|---|---|
| 1 | Mean-pooled CLIP frame features → T5-small decoder | BLEU-4 ≈ 0.03–0.48 after 30 epochs | No |
| 2 | MediaPipe + CLIP → Transformer gloss recognizer | BLEU 2.78, WER 99.91% | No |
| 3 | Attempt 2 + CTC auxiliary loss, weight 0.3 | BLEU 2.52, 30 epochs | No |
| 4 | Attempt 2 + CTC auxiliary loss, weight 0.6 | BLEU 2.63, 27 epochs (early stop) | No |
| — | "Modal best" noted in a pre-revival migration note (file since removed) | BLEU 2.36 | No; conflicts with the rows above |

Caveats for the table:

- BLEU came from an in-house, no-smoothing implementation (in the removed
  pre-revival trainer) that returns `0.0` when any n-gram count is zero; WER
  was over gloss tokens, not English text. Neither was validated against
  `sacrebleu` or `jiwer`.
- No held-out test split was used, and no metric log was kept.
- A "29% accuracy on 20 signs" note in an old extraction script (since removed
  from the tree) refers to a different isolated-sign experiment. It also has
  no retained artifact.

Do not compare these numbers to published sign-language translation work. They
are not comparable: the split, the metric implementation, and the data differ,
and none of it is verifiable.

## Reproducible today: the CPU smoke test

The revival adds `scripts/smoke_train.py`: a deterministic, CPU-only run on
synthetic landmark tensors. It checks that the model path (encode → decode →
loss → backward) executes and that metrics can be written. It does not measure
translation quality.

```bash
pip install -e ".[dev]"
make smoke
# equivalent to:
python scripts/smoke_train.py
```

It runs in under a minute without a GPU or any dataset, and writes:

- `runs/smoke/metrics.json` — `seed`, `steps`, `batch_size`, `device`,
  `wall_s`, `loss_start`, `loss_end`, `toy_token_accuracy`
- `runs/smoke/model.pt` — the toy checkpoint used by the inference CLI

Actual output, from `python scripts/smoke_train.py` (defaults:
`--steps 40 --batch-size 8 --out runs/smoke --seed 42`) on a CPU-only machine
running Python 3.12 / torch CPU in November 2026:

```json
{
  "seed": 42,
  "steps": 40,
  "batch_size": 8,
  "device": "cpu",
  "wall_s": 4.411,
  "loss_start": 1.584378072619438,
  "loss_end": 9.294285371197475e-06,
  "toy_token_accuracy": 1.0
}
```

The run takes roughly 5–15 seconds wall-clock on this machine depending on
load; the `wall_s` field covers the training loop only and is the one
non-deterministic value. Everything else is deterministic for a fixed seed:
repeated runs reproduced `loss_start`, `loss_end`, and `toy_token_accuracy`
exactly.

Interpretation: the loss falls to ~0 and toy token accuracy reaches 1.0, so the
encode → decode → loss → backward path is wired and learning. The toy corpus is
small and learnable by design, so saturation is expected; it proves plumbing,
not ASL ability. The absolute values are meaningless for ASL — the inputs and
targets are synthetic tensors, not real signing data.

## Current baseline (data required)

The primary current path is the official How2Sign split. It needs How2Sign
data and, for a real run, a GPU. The baseline now writes machine-readable
validation metrics and resumable checkpoints, but no trained checkpoint is
retained in this repository, so it is still not a reproducible benchmark.

```bash
python extract_how2sign_poses.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --splits train,val,test

python build_how2sign_h5.py \
  --data-dir /path/to/how2sign --cache-dir /path/to/pose_cache \
  --output how2sign_segments.h5

python train_seq2seq.py \
  --data how2sign_segments.h5 --save-dir runs/seq2seq_baseline --epochs 10

python scripts/evaluate_seq2seq.py \
  --data how2sign_segments.h5 \
  --checkpoint runs/seq2seq_baseline/best_checkpoint.pt \
  --split test --metrics-out runs/seq2seq_baseline/test_metrics.json
```

Notes:

- `train_seq2seq.py` selects the best checkpoint by validation BLEU-4 / WER
  (implemented with `sacrebleu` and `jiwer`) and writes `metrics.json`,
  `best_checkpoint.pt` and `latest_checkpoint.pt`.
- The attention-entropy ratio is now a diagnostic only. The seq2seq baseline
  can initialize from the pretrained encoder with
  `--pretrained-encoder checkpoints_temporal/best_encoder_weights.pt`
  (optionally `--freeze-encoder`), but no retained run has yet measured
  whether that helps.
- `scripts/evaluate_seq2seq.py` uses the checkpoint's training normalization
  and `max_src`; it refuses an H5 whose train statistics differ.
- The How2Sign segment builder computes normalization from training frames only.
- The older YouTube-ASL path remains available for a larger corpus. Its caches
  must have been written after the December 2026 time-grid fix; the segment
  split is video-level only and is not signer-held-out.

## What would make a result reproducible

A result becomes citable here when all of the following exist:

1. A fixed public split, checked in or published, with a documented license.
2. A deterministic training command (seed, config, hardware noted) that anyone
   can run.
3. A published checkpoint, or a model small enough to retrain cheaply.
4. An evaluation script that writes `metrics.json` (BLEU via `sacrebleu`, WER
   via `jiwer` or a documented equivalent) over a held-out test split.
5. The command and output added to this file, plus a note on what the number
   does and does not show.

That is roadmap milestone 4. Until then, no BLEU/WER value in this repository
should be presented as a current result.
