# Commercial Data Provenance Audit & Signer-Disjoint Split Spec (2026-12-22)

> **UPDATE (2026-12-22 — Track A Chosen):** The project owner confirmed this
> translator is **strictly free, non-commercial, and built for the Deaf
> community** (MIT code, **`CC BY-NC 4.0`** distributed weights with full
> attribution, zero ads/paid tiers/monetization). Accordingly, we are
> proceeding immediately on the non-commercial `CC BY-NC 4.0` research stack
> (`MoGloss`, `Uni-Sign`, `How2Sign`). Keep **`OpenASL` (`CC BY-NC-ND 4.0`)**
> cautious regarding derivative redistribution. This document is preserved as
> the audit record and blueprint if a commercial fork is ever pursued later.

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

## 5. Live YouTube-ASL Audit Results (2026-12-22)

> **Commercial status lock:** **No usable commercial corpus exists yet.** Do
> **not** start commercial training until direct written licenses, verified
> caption provenance, and a locked signer-disjoint split are secured.

Ran `scripts/audit_youtube_asl_licenses.py` (`050bf58`) over all **`11,096`**
unique IDs in `youtube_asl_video_ids.txt` via the official YouTube Data API v3
(`~222` quota units). The full manifest and channel-level outreach shortlist are
kept **strictly off GitHub** (backed up locally on Windows, `arch-lan`, and
`gdrive:ASL_PROJECT_Colab/youtube_asl_audit/`).

- **Manifest SHA-256:** `c415ff3e09fec05d89253ea45ad6832a5efdc6001b7f6e00d38539adc05149c8`

### Aggregate pool breakdown (`11,096` IDs)

| Pool | Videos | Channels | Hours | % of live non-kids hours |
|---|---:|---:|---:|---:|
| **`cc_candidate`** (`creativeCommon`, public, non-kids, non-age-restricted) | **`87`** | **`23`** | **`25.2 h`** | **`2.9%`** |
| **`research_only`** (Standard YouTube License) | **`9,312`** | **`2,041`** | **`840.8 h`** | **`97.1%`** |
| **`excluded`** | **`1,697`** | `389` | **`82.5 h`** | — |

Exclusion / classification reasons: `standard_youtube_license=9,312`,
`made_for_kids=1,082`, `missing_or_unavailable=485`, `privacy_unlisted=125`,
`public_cc_by_needs_legal_review=87`, `age_restricted=5` (`0` of the 87
`cc_candidate` videos are region-restricted; all 87 carry an unverified
`yt_caption_flag`).

Key findings:
- **Unviable for scraping:** `76%` of the `25.2 h` `cc_candidate` pool
  (**`19.2 h`** across `18` videos) comes from a single channel; the remaining
  `22` channels total only **`6.0 h`**. The draft `cc_candidate` split
  (`test=2` clusters / `0.1 h`, `val=2` clusters / `19.2 h`) is **unusable** and
  must not be reused.
- **Strong concentration for direct licensing** inside the `840.8 h`
  `research_only` pool:

| Top `N` standard-license channels | Videos | Hours | % of `840.8 h` |
|---|---:|---:|---:|
| Top `10` channels | `2,559` | **`360.2 h`** | **`42.8%`** |
| Top `25` channels | `3,345` | **`428.1 h`** | **`50.9%`** |
| Top `50` channels | `4,158` | **`488.1 h`** | **`58.1%`** |
| Top `100` channels | `4,947` | **`562.4 h`** | **`66.9%`** |
| Top `200` channels | `5,701` | **`641.1 h`** | **`76.2%`** |

### Strategic pivot

1. **Direct creator / Deaf-community licensing (primary commercial path):**
   Use the off-repo top-50 outreach shortlist (`outreach_top50.csv`/`.md`) to
   prioritize Deaf-led and institutional channels. Before contacting or signing,
   have a human verify who actually owns the **videos**, **signer/performer
   rights**, **captions**, and any **background music** (not just the uploader
   account), and include clear attribution + opt-out terms.
2. **Parallel R&D track (research-only):** Build and validate our clean MIT
   `207`-d RTMPose 2-stage training pipeline (`MMM` → `joint` → `T5-base`)
   strictly for research development. Keep How2Sign / MoGloss / YouTube-ASL
   research weights and precomputed features walled off from commercial builds.
3. **Supplementary sources:** Treat US federal public-domain ASL videos as a
   small add-on only (verifying contractor/interpreter/performer rights per
   agency), and consider commissioned recordings for target vertical domains and
   **G3** Deaf-signer evaluation.

## 6. Immediate action checklist (before commercial training)

1. Vet the off-repo top-50 `research_only` outreach shortlist (confirm ASL
   content, Deaf-led/institutional status, signer/caption/music ownership).
2. Secure written commercial licenses (with attribution + opt-out rights) for
   enough diverse signers/channels to clear scale and minimum-cluster targets.
3. Lock the signer-disjoint split (`train` / `val` / `test`, `≥ 20` test
   clusters, stratified, SHA-256 pinned) with an automated leakage test.
4. Confirm counsel sign-off on `RTMPose` (`cocktail14`), `CC BY` attribution
   obligations, and final chain of title before shipping any commercial weights.
