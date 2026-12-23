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
- **Project license direction (decided 2026-12-22 — Track A):** This tool is
  **strictly free, non-commercial, and built for the Deaf community** — MIT
  code, **`CC BY-NC 4.0`** distributed weights with full upstream attribution,
  no ads/paid tiers/monetization, and explicit safety disclaimers (never
  medical/legal/emergency interpreting). That unlocks `HenryH101/MoGloss`
  (`1,112 h` RTMPose shards + weights), `ZechengLi19/Uni-Sign`, and `How2Sign`
  immediately. (`OpenASL` `CC BY-NC-ND 4.0` stays quarantined until counsel
  reviews derivative redistribution; direct scraping of Standard YouTube
  License videos remains off-limits.) If a commercial fork is ever needed
  later, see [docs/COMMERCIAL_DATA_AUDIT.md](docs/COMMERCIAL_DATA_AUDIT.md).

## Next milestones (priority order)

### 1. Head-to-head base-model comparison (`Uni-Sign` vs `MoGloss`) — DONE 2026-12-22
Evaluate `ZechengLi19/Uni-Sign` (`how2sign_pose_only_slt.pth`, published
re-scored `14.94` norm B4) side-by-side against `MoGloss` (`all_data.pt`,
`11.16` norm B4 / `10.38` 13a on How2Sign test, `4.39` / `9.34` stream on CSK)
on **both** the official `2,342`-clip How2Sign `test` split and the
out-of-domain 23.4-min `S5sr1RY-uoo` walkthrough with `none`/`shuffle`/`zero`.

**Result:** on the common **2,342** How2Sign test IDs, Uni-Sign wins in-domain
(`14.95` vs MoGloss `11.16` norm B4; `14.51` vs `10.38` 13a). On the same
**156** CSK spans with matched decoding, MoGloss wins out-of-domain (`4.39` vs
Uni-Sign `1.96` B4; stream B4 `9.34` vs `5.87`). **Decision: keep MoGloss as
the primary base for the in-the-wild community translator; Uni-Sign is an
in-domain specialist / potential teacher or ensemble member.** Details:
[docs/UNISIGN_VS_MOGLOSS_2026-12-22.md](docs/UNISIGN_VS_MOGLOSS_2026-12-22.md).

**Done when:** winner is picked on both in-domain accuracy and in-the-wild
generalization, with concrete failure modes cataloged (fingerspelling, rare
vocab, domain hallucinations).

### 2. Build/fine-tune the best free community model (`207`-d RTMPose)
Starting from the strongest `CC BY-NC 4.0` base/shards (`MoGloss` `1,112 h`
RTMPose data or `Uni-Sign`), improve real-world usability:
- Fine-tuning / adaptation & anti-hallucination decoding + low-confidence
  abstention (so silent gallery walks / B-roll emit blank/uncertain instead of
  `"Mr. Wonka"`).
- Cadence/motion-boundary segmentation (secondary to model/vocab quality;
  oracle boundaries added `+0.56` B4 on CSK).
- Distillation / lighter `T5-small` @ `12 fps` (`arXiv:2605.09554`) or
  streaming (`SHuBERT-ByT5`, `arXiv:2607.09611`) so Deaf users can run it free
  on consumer CPUs/laptops without a data-center GPU.

**Done when:** beats our frozen baseline (`MoGloss all_data.pt`: `11.16` norm
B4 / `96.64%` WER on How2Sign test, `4.39` / `99.1%` on CSK) with
`none > shuffle > zero` and lower hallucination rate on sparse spans.

### 3. Deaf-community evaluation & semantic metrics
Move beyond surface BLEU/WER by adding semantic evaluation (BLEURT /
question-based checks like `SLU-2K`, `arXiv:2606.03788`) and structured
evaluation with Deaf ASL signers, including clear UX limits (never presenting
model outputs as medical/legal/emergency interpreting) and full attribution.

**Started 2026-12-23 (not complete):** added a one-command CPU-only file-drop
app ([scripts/local_app.py](../scripts/local_app.py),
[docs/LOCAL_CPU_APP_2026-12-23.md](LOCAL_CPU_APP_2026-12-23.md)) with confidence
prompts, story-leak flags, SRT export and safety/licence notices, plus a draft
[Deaf-signer feedback kit](SIGNER_FEEDBACK_KIT_2026-12-23.md) and response
template. **No signer sessions have been conducted yet**; semantic metrics are
still future work.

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
