# Roadmap

**Status: active development (updated 2026-12-22).** This file is the source
of truth for what is next. Each milestone is checkable. [RESULTS.md](RESULTS.md)
and [docs/GROUNDING_RESULTS_2026-12-22.md](docs/GROUNDING_RESULTS_2026-12-22.md)
record what is actually measured today.

## Where the project is (2026-12-22)

- **Input-blindness solved on How2Sign 270 videos:** canonical `1,408`-d
  features (`pose_features.py`) + multi-positive Sign↔Text InfoNCE
  (`train_contrastive.py`) + Flan-T5-small (`train_pose2t5.py`) beat both
  `shuffle` and `zero` on retrieval and generation.
- **Working local research translator:** `rtmpose_features.py` (`207`-d
  COCO-WholeBody) + standalone MIT `mogloss_translator.py` (`MotionEncoder →
  Linear → T5-base`) + video/long-video/webcam CLIs run locally on Windows CPU
  and Colab T4 (research-only `cc-by-nc-4.0` weights from `HenryH101/MoGloss`).
- **What is still missing for market release:** **our own commercial-clean
  trained weights** (zero `cc-by-nc-4.0` training data/weights), better
  sentence-boundary segmentation, hallucination/confidence filtering, and
  Deaf-signer evaluation.

## Next milestones (priority order)

### 1. Real sentence-boundary segmentation & confidence filtering
Replace fixed `0.5s` hand-absent pause splitting in
`scripts/translate_long_video.py` with cadence/motion-boundary segmentation
(inspired by `StreamSLST`, `arXiv:2611.00055`), and add low-confidence
abstention so out-of-domain segments flag uncertainty instead of emitting
training-corpus leaks (e.g., `"Mr. Wonka"`, `"Mrs. Teavee"`).

**Done when:** evaluated on cached in-the-wild RTMPose traces (starting with
`christine_sun_kim_rtm_full.npz`) and How2Sign test clips, showing fewer
mid-sentence splits and fewer obvious hallucinated proper nouns.

### 2. Commercial-clean training pipeline (`207`-d RTMPose + 2-stage pretraining)
Adopt the proven 2026 recipe (`MoGloss`, `arXiv:2611.25333`, MIT code):
Stage 1 masked motion modeling → Stage 2 joint masked motion + pseudo-gloss /
sentence-embedding grounding → Stage 3 linear + `T5-base` (or `T5-small` at
`12 fps` for edge/mobile per `arXiv:2605.09554`), optionally followed by GRPO
(`RVLF`, `arXiv:2512.07273`). Audit all upstream dataset licenses (e.g.
YouTube-ASL CC BY 4.0 and licensed Deaf-community data) before training any
commercial checkpoint.

**Done when:** a commercial-clean checkpoint trained with this MIT pipeline
beats `zero` and `shuffle` decisively on a held-out signer-disjoint test split
and has documented data-license provenance.

### 3. Deaf-community evaluation & semantic metrics
Move beyond surface BLEU/WER by adding semantic evaluation (BLEURT /
question-based checks like `SLU-2K`, `arXiv:2606.03788`) and structured
evaluation with Deaf ASL signers, including clear UX limits (never presenting
research outputs as medical/legal interpreting).

### 4. Legacy / completed items from 2026-11–12
- **Pretrained encoder loading in `train_seq2seq.py`:** done (with `conv_kernel=8` alignment and segment-H5 support in `train_temporal_encoder.py`).
- **Trimming always-zero dims (351 dead dims):** done in `pose_features.py` (1,408-d canonical) and superseded for live inference by `rtmpose_features.py` (`207`-d).
- **Hyphen-leading `--video-names` extractor bug:** fixed via `--video-names-file` in `extract_how2sign_poses.py`.
- **Mojibake repair & order-swap temporal control:** done (`how2sign_data.clean_text()`, `scripts/make_order_swap_h5.py`).
- **MoGloss/How2Sign name-selection pilot:** completed null v2 retrain and shelved ([docs/MOGLOSS_NAME_PILOT.md](docs/MOGLOSS_NAME_PILOT.md)).
- **Libras support:** still planned once the commercial-clean ASL pipeline is validated.

## Explicit non-goals / do not repeat

- Do not re-run the mean-pooled CLIP → T5 or gloss-recognizer experiments
  without reading [docs/FAILED_APPROACHES.md](docs/FAILED_APPROACHES.md) first.
- Do not report BLEU/WER without a retained artifact, a named split, and the
  command that produced it.
- Do not describe webcam or real-time translation as working until a trained
  landmark → text model exists and milestone 4 has numbers.

## Proposing changes to the roadmap

Open an issue (or a PR) with the milestone you want to change, why, and what
"done" should mean. Keep milestones small enough to finish and checkable from
the outside.
