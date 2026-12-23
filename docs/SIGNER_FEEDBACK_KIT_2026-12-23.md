# Deaf-signer feedback pilot — kit

**Status: draft kit, not yet fielded.** No signer feedback has been collected.
This is a plan for an exploratory feedback session, not a validation claim.

## Purpose

Learn from Deaf ASL signers whether the app's transcript helps them understand
short videos, where it misleads, and whether the `[uncertain]` badge is useful.
Do not frame this as "Deaf people approved the translator"; 3–5 participants
and 20–30 clips cannot support that claim.

## Participants and consent

- 3–5 Deaf ASL signers, recruited through community contacts; value lived ASL
  and Deaf-community experience over English-only academic fluency.
- Agree compensation/recognition and how findings will be shared before
  recruiting. Offer accessible communication (e.g. ASL interpreter, chat) as
  needed.
- Before starting, explain: research prototype, outputs are often wrong, not a
  medical/legal/emergency interpreter, participation is voluntary, they may
  stop or skip any clip.
- Do not record video/audio unless explicitly and separately consented.
  Store responses under a pseudonymous participant ID. Do not post clips or
  full transcripts publicly.
- Use only clips you have permission to share in this setting. How2Sign is
  CC BY-NC 4.0 research-only; CSK clips come from a public YouTube walkthrough.
  Do not redistribute source datasets.

## Materials (proposed)

- 20–30 short clips: a mix of ~10 CSK walkthrough spans and ~10 How2Sign
  validation clips, across different confidence levels and signer/video styles.
  This is a convenience sample; record the source and ID/times for each.
- Run each clip through the local app at the settings under test. Do not show
  the human reference or WER/BLEU before ratings.
- Recommended design for the badge question: half of clips with confidence
  labels, half without (same clips not shown twice), randomized order.
  This is exploratory; do not over-interpret small paired differences.
- Template: `docs/signer_feedback_template.csv` (copy and add rows).

## Session protocol (45–60 min)

1. **Intro and consent** (~5 min): scope, safety, no right/wrong answers,
   how data will be used.
2. **Clip review** (~30–40 min): for each clip, show it once, let the
   participant read the generated transcript as a viewer would, then ask the
   questions below. Avoid explaining model internals during rating.
3. **Closing interview** (~10 min): what helps, what hurts, where it would be
   dangerous, what a better tool would need, and whether they would use it for
   a rough search/preview.
4. Debrief: share key themes and how findings will be reported. Thank them.

## Questions per clip (record in the CSV)

- **Meaning rating (0–3):** 0 none, 1 some, 2 most, 3 complete.
- **Added content (hallucination):** What appears in the transcript that was
  not signed? (free text + yes/no)
- **Missing meaning:** What important meaning/names/fingerspelling are missing
  or wrong? (free text)
- **Risk if relied on (1–5):** 1 no risk, 5 serious risk in this clip's
  context.
- **Confidence badge (when shown):** Did `[uncertain]` help? yes / no / unsure.
- **Overall usefulness for a rough preview:** 1–5.
- **Open comment:** anything surprising or important.

Do not lead the participant; accept "I don't know" and do not force a numeric
rating. A wrong transcript can still be useful as a search hint—ask about both
comprehension and risk.

## Analysis and reporting

- Report counts/percentages and paired comparisons by condition, with exact
  denominator; never report only the flattering examples.
- Categorize errors qualitatively: omission, wrong subject/name,
  hallucinated content, fingerspelling, grammar/meaning inversion, unsafe or
  embarrassing output.
- Quote participants only with explicit permission and context. Do not claim
  population-level support from a small convenience sample.
- Write a short report with limitations, what changed in the app, and what
  remains unsolved; share it with participants.
- Until this is done, public descriptions should say "research preview; no
  Deaf-signer evaluation yet".

## Required follow-through

- Prepare clip files and a blind order that respects the source licences.
- Record consent and feedback; keep them local/private.
- Update this doc with dates, participant count, and findings once sessions
  actually happen.
