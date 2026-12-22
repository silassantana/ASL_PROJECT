# Commercial Data Provenance Audit & Signer-Disjoint Split Spec (2026-12-22)

> **Purpose:** Gate our next milestone — training our own commercial-clean MIT
> `207`-d RTMPose + `MoGlossTranslator` pipeline — behind an explicit
> **license/provenance firewall**, a **locked signer-disjoint split**, and
> **concrete quality targets** against our frozen external baselines.
> **Not legal advice:** final commercial sign-off requires counsel review.

---

## 1. Research-only vs. commercial-clean firewall

External-checkpoint evaluations are **frozen** as of `8ca0a9f` (`docs/GROUNDING_RESULTS_2026-12-22.md`).
No weights, pseudo-glosses, pre-extracted keypoints, or training splits from the
**Research-only** rows below may ever enter a commercial training run.

| Asset | Type | License / Terms | Commercial training? | Notes |
|---|---|---|---|---|
| `ASL_PROJECT` code | Code | MIT | **YES** | Our own code |
| `hongrui16/MoGloss` code | Code (reference) | MIT | **YES** | Architecture reference only |
| `HenryH101/MoGloss` weights & shards (`all_data.pt`, `how2sign/*.tar`, etc.) | Weights / data | `CC BY-NC 4.0` | **NO** | Research benchmarks only |
| `ZechengLi19/Uni-Sign` weights | Weights | `CC BY-NC 4.0` | **NO** | Research reference only |
| **How2Sign** (`D:\how-to-sign`) | Dataset | `CC BY-NC 4.0` | **NO** | Research-only baseline/eval |
| **OpenASL** (`chevalierNoir/OpenASL`) | Dataset | `CC BY-NC-ND 4.0` | **NO** | Non-commercial + no-derivatives |
| **ASL Citizen** | Dataset (isolated) | Microsoft Research terms | **NO (until cleared)** | Verify commercial clause before any use |
| **YouTube-ASL** ID list (`youtube_asl_video_ids.txt`, `11,096` unique IDs) | Annotations / IDs | `CC BY 4.0` (release card) | **CONDITIONAL** | **Dataset card ≠ video rights.** Per-video license, availability, ToS, and creator consent must be audited before commercial training (see §2). |
| **Licensed Deaf-community corpora** (future direct partnerships) | Video + captions | Signed license agreement | **YES** | Gold standard for quality, consent, and clean IP |
| `google-t5/t5-base`, `google/flan-t5-small` | Backbone weights | Apache-2.0 | **YES** | Verify model card pin at training time |
| `rtmlib` / **RTMPose (`rtmw-dw-l-m`)** | Pose extractor | Apache-2.0 (OpenMMLab) | **YES (with counsel note)** | Checkpoint trained on `cocktail14`; review upstream sub-dataset terms before proprietary SaaS deployment |

---

## 2. Chain-of-title requirements for `youtube_asl_video_ids.txt`

Before using **any** video from `youtube_asl_video_ids.txt` (`11,096` unique IDs)
in commercial training, an automated metadata audit must record and verify:

1. **Availability & status:** Video is public, not deleted/private/age-restricted,
   and not marked `"made for kids"` or otherwise restricted.
2. **Per-video YouTube license:** Check `license` metadata from YouTube
   (`Creative Commons Attribution` vs `Standard YouTube License`).
   - *Standard YouTube License* videos may **not** be placed in the commercial
     training pool without explicit written permission from the creator/channel.
   - *CC BY* videos must retain **attribution metadata** (`video_id`, `channel_id`,
     `channel_title`, `license`, `audit_timestamp_utc`, `url`).
3. **Channel / creator identity:** Capture `channel_id` and `uploader` so we can:
   - honor opt-out / takedown requests cleanly (retrain without that channel), and
   - enforce **channel-disjoint** (= proxy signer-disjoint) splits in §3.
4. **Caption provenance:** Record whether captions come from the official
   YouTube-ASL release (`CC BY 4.0` annotations) or creator-uploaded tracks;
   exclude unverified auto-captions from held-out `val`/`test`.
5. **Audit manifest format** (stored off-repo, hash-pinned in git):
   - One JSONL row per audited video: `video_id`, `channel_id`, `license`,
     `status`, `duration_s`, `language`, `has_human_captions`, `audited_at_utc`,
     `pool` (`cc_candidate` | `research_only` | `excluded`), `reason`,
     `made_for_kids`, `age_restricted`, `region_restricted`,
     `yt_caption_flag`, `caption_provenance`.
   - Record the SHA-256 hash of the frozen manifest in this repo before training.
   - Note: `cc_candidate` is a **first-pass triage pool** (public, non-kids,
     non-age-restricted, `creativeCommon`), not final chain-of-title clearance.

*(Note: Never bypass YouTube anti-bot checks or download restricted videos. Only
audit publicly accessible metadata using authorized API/client access.)*

---

## 3. Locked signer-disjoint split specification

Video-ID disjointness (like our `0/2,342` How2Sign `test` audit) does **not**
prevent the same signer appearing in both train and test. Our commercial split
must satisfy:

1. **Primary grouping key:** `channel_id` (plus manual signer-ID merge list for
   known multi-channel creators / anthology channels).
2. **Strict partition:** Every clip from a `channel_id` / signer cluster lives in
   **exactly one** of `train`, `val`, or `test`.
   - Zero clip overlap, zero video-ID overlap, zero `channel_id` overlap, and
     zero known signer overlap across splits.
3. **Stratification:** Balance `val` and `test` across:
   - signing style (monologue, instructional, conversational, storytelling),
   - lighting / framing (studio vs webcam vs handheld),
   - duration buckets (short `<3 s`, medium `3–8 s`, long `>8 s`).
4. **Suggested sizes (once audited pool is counted):**
   - `test`: **10%** of channels (minimum `20` distinct channels, `≥ 1,500` clips),
     **locked once and never used for tuning or early stopping**.
   - `val`: **10%** of channels (minimum `15` distinct channels) for checkpoint
     selection and decoding hyperparameters.
   - `train`: remaining **80%** of channels.
5. **Lock & commit:** Commit only the non-PII split ID lists (or SHA-256 hashes
   + aggregate counts) and automated split-leakage unit test before starting
   Stage 1 pretraining.

---

## 4. Explicit quality targets (not just `> zero / shuffle`)

Passing `real > shuffle > zero` is a **mandatory sanity gate**, **not** a
success criterion. Every commercial candidate checkpoint must be evaluated on
the locked signer-disjoint `test` set with:
- `asl_metrics.py` (normalized BLEU-4, BLEU-1, WER),
- case-sensitive `sacreBLEU-13a` BLEU-4,
- per-video BLEU-4 distribution (`min`, `P25`, `median`, `P75`, `max`),
- `none` / `shuffle` / `zero` controls + unique-output diversity.

| Gate | Target (locked signer-disjoint `test`) | Rationale |
|---|---|---|
| **G0 — Grounding sanity** | `none` beats both `shuffle` and `zero` by `≥ 2×` on BLEU-4; unique `≥ 80%` | Proves pose signal reaches decoder |
| **G1 — First commercial v0 milestone** | Norm BLEU-4 **`≥ 6.0`**, WER **`≤ 95%`**, `P25 ≥ 2.0` | Beats our in-repo `1.62` baseline substantially on unseen signers |
| **G2 — Match frozen external baseline range** | `sacreBLEU-13a` **`≥ 10.0`** (cf. `MoGloss all_data.pt` `10.38` on How2Sign test; `Uni-Sign` pose-only `14.94` norm) | Competitive with open research pose-only baselines without NC weights |
| **G3 — Deaf-community pilot readiness** | Human Deaf-signer comprehension & fidelity review on `≥ 100` stratified clips (no hallucination in safety-critical domains) | BLEU/WER alone cannot validate ASL meaning, NMS, or user safety |

*Segmentation & abstention sequencing:* Do **not** make segmentation the critical
path before G1. On the 23.4-min CSK benchmark, oracle boundaries added only
`+0.56` BLEU-4 (`+0.99` Stream B4), while domain shift, vocabulary coverage, and
hallucinations dominated. Invest in confidence/abstention and boundary refinement
**after** G1 is achieved on a commercial-clean checkpoint.

---

## 5. Immediate action checklist (before writing training code)

1. Run a metadata-only license/availability audit over `youtube_asl_video_ids.txt`
   (using YouTube Data API v3 or public metadata, respecting ToS/quotas) to count
   how many of the `11,096` IDs are currently live **and** `Creative Commons Attribution`.
2. Measure the gap between that `CC BY` subset and our scale target (~`500–1,000+`
   hours); if small, prioritize **direct licensed Deaf-community data partnerships**.
3. Build and lock the channel/signer-disjoint split (`train` / `val` / `test`)
   with an automated leakage check before kicking off Stage 1 MMM pretraining.
4. Confirm counsel sign-off on `RTMPose` (`cocktail14`) and `CC BY` attribution
   obligations before shipping any commercial weights or service.
