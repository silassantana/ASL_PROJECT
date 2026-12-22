#!/usr/bin/env python3
"""Benchmark ASL -> English video translation against reference .srt / .vtt subtitles.

Three ways to run it:

1. **Direct .srt comparison (instant, no GPU / no model needed):**
   Compare an already-generated translator ``.srt`` (e.g. from
   ``translate_long_video.py``) against a reference ``.srt`` / ``.vtt``:

       python scripts/eval_video_vs_subtitles.py \
         --pred-srt path/to/pred.srt \
         --subtitles path/to/ref.en.vtt \
         --out-dir outputs/eval_csk

2. **Single video (or cached RTMPose .npz) + subtitle-span evaluation:**
   Extracts (or loads) RTMPose keypoints once, translates each active merged
   subtitle span (filtered by ``--min-hand-frac``, default ``0.25``; pass
   ``0.0`` to include every merged span) under ``none`` / ``zero`` / ``shuffle``,
   and reports per-span and boundary-independent stream metrics:

       python scripts/eval_video_vs_subtitles.py \
         --features D:/asl_data/samples/christine_sun_kim_rtm_full.npz \
         --subtitles path/to/csk.en.vtt \
         --checkpoint D:/asl_checkpoints/mogloss/weights/mogloss/setting_b/translation/mmm_joint/all_data.pt \
         --ablations none,zero,shuffle \
         --out-dir outputs/eval_csk

3. **Batch manifest across multiple videos (``--manifest eval.json``):**
   JSON list of objects, each with ``name``, ``subtitles``, and one of
   ``features``, ``video``, or ``pred_srt``.  Produces a per-video and
   corpus-wide summary table plus ``summary.json`` and ``report.md``.

Note: Never mix this tool with automatic subtitle leakage — subtitles are used
strictly as **held-out evaluation targets** (and optional span boundaries).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from asl_metrics import compute_metrics, ensure_metrics_available, normalize_text  # noqa: E402

_TS_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")
_SOUND_ONLY_RE = re.compile(r"^\s*(?:[\[(][^\]\)]*[\])]\s*)+$")
_BRACKET_RE = re.compile(r"[\[(](?:music|applause|laughter|silence|cheering|inaudible|singing|sighs?|groans?)[\])]", re.I)


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _clean_cue_text(raw: str) -> str:
    text = html.unescape(_TAG_RE.sub("", raw))
    text = _BRACKET_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_rolling_overlap(prev_lines: list[str], cur_lines: list[str]) -> list[str]:
    """Drop the longest prefix of ``cur_lines`` that matches a suffix of ``prev_lines``."""
    max_k = min(len(prev_lines), len(cur_lines))
    for k in range(max_k, 0, -1):
        if prev_lines[-k:] == cur_lines[:k]:
            return cur_lines[k:]
    return cur_lines


def parse_subtitles(path: str | Path, *, dedup_rolling: bool | None = None) -> list[dict]:
    """Parse ``.srt`` or ``.vtt`` cues into ``[{"start_s", "end_s", "text"}, ...]``.

    Strips WebVTT tags, HTML entities, and sound-effect markers like ``[Music]``.
    Rolling-caption suffix/prefix deduplication runs when ``dedup_rolling=True``,
    or automatically for ``.vtt`` / ``WEBVTT`` files; ``.srt`` files preserve
    repeated cues verbatim so looping translator predictions are never dropped.
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", raw.strip())
    is_vtt = p.suffix.lower() == ".vtt" or raw.lstrip().startswith("WEBVTT")
    use_rolling_dedup = is_vtt if dedup_rolling is None else bool(dedup_rolling)
    cues: list[dict] = []
    last_lines: list[str] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        ts_idx = None
        match = None
        for i, ln in enumerate(lines[:3]):
            m = _TS_RE.search(ln)
            if m:
                ts_idx = i
                match = m
                break
        if match is None or ts_idx is None:
            continue
        start_s = _to_seconds(*match.groups()[:4])
        end_s = _to_seconds(*match.groups()[4:])
        if end_s <= start_s:
            continue
        body_lines = lines[ts_idx + 1 :]
        cleaned_lines: list[str] = []
        for ln in body_lines:
            cleaned = _clean_cue_text(ln)
            if not cleaned or _SOUND_ONLY_RE.match(cleaned):
                continue
            if use_rolling_dedup and cleaned_lines and cleaned == cleaned_lines[-1]:
                continue
            cleaned_lines.append(cleaned)
        if not cleaned_lines:
            continue
        if use_rolling_dedup:
            kept_lines = _strip_rolling_overlap(last_lines, cleaned_lines)
            last_lines = cleaned_lines
            if not kept_lines:
                continue
        else:
            kept_lines = cleaned_lines
        text = " ".join(kept_lines)
        cues.append({"start_s": round(start_s, 3), "end_s": round(end_s, 3), "text": text})
    return cues


def merge_cues(
    cues: list[dict],
    *,
    max_seg_s: float = 10.0,
    max_gap_s: float = 1.0,
    min_seg_s: float = 1.0,
) -> list[dict]:
    """Merge short adjacent subtitle cues into natural sentence-length spans."""
    if not cues:
        return []
    merged: list[dict] = []
    cur = dict(cues[0])
    for cue in cues[1:]:
        gap = cue["start_s"] - cur["end_s"]
        new_dur = cue["end_s"] - cur["start_s"]
        ends_sentence = cur["text"].rstrip().endswith((".", "!", "?"))
        if gap <= max_gap_s and new_dur <= max_seg_s and not (ends_sentence and (cur["end_s"] - cur["start_s"]) >= min_seg_s):
            cur["end_s"] = cue["end_s"]
            cur["text"] = f"{cur['text']} {cue['text']}".strip()
        else:
            if (cur["end_s"] - cur["start_s"]) >= min_seg_s:
                merged.append(cur)
            cur = dict(cue)
    if (cur["end_s"] - cur["start_s"]) >= min_seg_s:
        merged.append(cur)
    return merged


def align_pred_srt_with_unmatched(
    pred_cues: list[dict], ref_cues: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Align each predicted cue to its max-overlap reference span and track unmatched cues.

    Returns ``(aligned_pairs, unmatched_preds)``. Any predicted cue that has zero
    temporal overlap with every reference span is returned in ``unmatched_preds``
    so hallucinations in gaps are reported and penalized by stream metrics rather
    than silently dropped.
    """
    buckets: list[list[str]] = [[] for _ in ref_cues]
    unmatched: list[dict] = []
    for pred in pred_cues:
        p0, p1 = pred["start_s"], pred["end_s"]
        best_idx = -1
        best_overlap = 0.0
        for idx, ref in enumerate(ref_cues):
            overlap = min(ref["end_s"], p1) - max(ref["start_s"], p0)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx
        if best_idx >= 0:
            buckets[best_idx].append(pred["text"])
        else:
            unmatched.append({
                "start_s": p0,
                "end_s": p1,
                "text": pred["text"],
                "word_count": len(normalize_text(pred["text"]).split()),
            })
    aligned = [
        {
            "start_s": ref["start_s"],
            "end_s": ref["end_s"],
            "reference": ref["text"],
            "prediction": " ".join(parts).strip(),
        }
        for ref, parts in zip(ref_cues, buckets)
    ]
    return aligned, unmatched


def align_pred_srt_to_refs(pred_cues: list[dict], ref_cues: list[dict]) -> list[dict]:
    """Align each predicted cue to the reference span with maximum temporal overlap."""
    aligned, _ = align_pred_srt_with_unmatched(pred_cues, ref_cues)
    return aligned


def _token_f1_overlap(pred: str, ref: str) -> float:
    pt = set(normalize_text(pred).split())
    rt = set(normalize_text(ref).split())
    if not pt or not rt:
        return 0.0
    inter = len(pt & rt)
    if inter == 0:
        return 0.0
    prec = inter / len(pt)
    rec = inter / len(rt)
    return 2.0 * prec * rec / (prec + rec)


def _build_video_streams(
    pairs: list[dict], unmatched_preds: list[dict] | None = None
) -> tuple[str, str]:
    """Return ``(pred_stream, ref_stream)`` ordered by timestamp within a single video."""
    pred_events: list[tuple[float, str]] = [
        (p["start_s"], p["prediction"]) for p in pairs if p["prediction"].strip()
    ]
    for u in unmatched_preds or []:
        if u["text"].strip():
            pred_events.append((u["start_s"], u["text"]))
    pred_events.sort(key=lambda item: item[0])
    ref_events = sorted(((p["start_s"], p["reference"]) for p in pairs), key=lambda item: item[0])
    return (
        " ".join(text for _, text in pred_events),
        " ".join(text for _, text in ref_events),
    )


def _score_stream_lists(pred_streams: list[str], ref_streams: list[str]) -> dict:
    """Compute boundary-independent stream metrics over one or more per-video streams."""
    sm = compute_metrics(pred_streams, ref_streams)
    pred_joined = " ".join(pred_streams)
    ref_joined = " ".join(ref_streams)
    pw = sum(len(normalize_text(s).split()) for s in pred_streams)
    rw = sum(len(normalize_text(s).split()) for s in ref_streams)
    return {
        "bleu": sm["bleu"],
        "bleu_1": sm["bleu_1"],
        "wer": sm["wer"],
        "token_f1": _token_f1_overlap(pred_joined, ref_joined),
        "length_ratio": float(pw / max(rw, 1)),
        "pred_words": pw,
        "ref_words": rw,
    }


def _stream_metrics(
    pairs: list[dict], unmatched_preds: list[dict] | None = None
) -> dict:
    """Boundary-independent timeline metrics including any unmatched predictions."""
    pred_stream, ref_stream = _build_video_streams(pairs, unmatched_preds)
    return _score_stream_lists([pred_stream], [ref_stream])


def _aggregate_corpus_metrics(results: list[dict]) -> dict:
    """Aggregate per-span and per-video stream metrics across multiple videos.

    Each video's stream is built using only its own timestamps before scoring
    corpus-wide, preventing cross-video timestamp interleaving.
    """
    by_mode_pairs: dict[str, list[dict]] = {}
    by_mode_unmatched: dict[str, list[dict]] = {}
    by_mode_streams: dict[str, tuple[list[str], list[str]]] = {}
    for res in results:
        for mode, block in res["ablations"].items():
            pairs = block["pairs"]
            unmatched = block.get("unmatched_preds") or []
            by_mode_pairs.setdefault(mode, []).extend(pairs)
            by_mode_unmatched.setdefault(mode, []).extend(unmatched)
            ps, rs = _build_video_streams(pairs, unmatched)
            preds_l, refs_l = by_mode_streams.setdefault(mode, ([], []))
            preds_l.append(ps)
            refs_l.append(rs)

    corpus: dict[str, dict] = {}
    for mode, pairs in by_mode_pairs.items():
        if not pairs:
            continue
        m = _score_pairs(pairs, unmatched_preds=by_mode_unmatched.get(mode))
        m["stream"] = _score_stream_lists(*by_mode_streams[mode])
        corpus[mode] = m
    return corpus


def _score_pairs(
    pairs: list[dict], *, unmatched_preds: list[dict] | None = None
) -> dict:
    preds = [p["prediction"] for p in pairs]
    refs = [p["reference"] for p in pairs]
    m = compute_metrics(preds, refs)
    pred_words = sum(len(normalize_text(p).split()) for p in preds)
    ref_words = sum(len(normalize_text(r).split()) for r in refs)
    unmatched = unmatched_preds or []
    unmatched_words = sum(len(normalize_text(u["text"]).split()) for u in unmatched)
    m["length_ratio"] = float(pred_words / max(ref_words, 1))
    m["unique_preds"] = len({normalize_text(p) for p in preds})
    m["mean_token_f1"] = float(np.mean([_token_f1_overlap(p, r) for p, r in zip(preds, refs)]))
    m["unmatched_pred_count"] = len(unmatched)
    m["unmatched_pred_words"] = unmatched_words
    m["stream"] = _stream_metrics(pairs, unmatched)
    return m


def _fmt_time(seconds: float) -> str:
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _filter_spans_by_hands(
    scores_arr: np.ndarray,
    times_arr: np.ndarray,
    ref_spans: list[dict],
    min_hand_frac: float,
) -> tuple[list[tuple[dict, np.ndarray]], list[dict]]:
    """Split ``ref_spans`` into active spans (with frame indices) and skipped spans."""
    from rtmpose_features import DEFAULT_CONF_THRESHOLD

    hand_vis = (
        (scores_arr[:, 91:112].mean(axis=1) > DEFAULT_CONF_THRESHOLD)
        | (scores_arr[:, 112:133].mean(axis=1) > DEFAULT_CONF_THRESHOLD)
    )
    active_spans: list[tuple[dict, np.ndarray]] = []
    skipped_spans: list[dict] = []
    for span in ref_spans:
        idx = np.where((times_arr >= span["start_s"]) & (times_arr <= span["end_s"]))[0]
        if len(idx) < 4:
            skipped_spans.append({
                "start_s": span["start_s"],
                "end_s": span["end_s"],
                "reason": "too_few_frames",
                "frames": int(len(idx)),
            })
            continue
        hand_frac = float(hand_vis[idx].mean())
        if hand_frac < min_hand_frac:
            skipped_spans.append({
                "start_s": span["start_s"],
                "end_s": span["end_s"],
                "reason": "low_hand_frac",
                "hand_frac": round(hand_frac, 4),
            })
            continue
        active_spans.append((span, idx))
    return active_spans, skipped_spans


def _evaluate_one_model(
    name: str,
    feats_all: np.ndarray,
    scores_arr: np.ndarray,
    times_arr: np.ndarray,
    ref_spans: list[dict],
    model,
    tokenizer,
    cfg: dict,
    device,
    *,
    ablations: list[str],
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    repetition_penalty: float,
    min_hand_frac: float,
) -> dict:
    from mogloss_translator import translate_features

    active_spans, skipped_spans = _filter_spans_by_hands(
        scores_arr, times_arr, ref_spans, min_hand_frac
    )
    if not active_spans:
        raise RuntimeError(f"{name}: no active signing spans matched the subtitle timestamps")
    if skipped_spans:
        print(
            f"  [{name}] span filter (min_hand_frac={min_hand_frac:.2f}): "
            f"kept {len(active_spans)}/{len(ref_spans)} spans "
            f"(skipped {len(skipped_spans)} low-hand/short spans)",
            flush=True,
        )

    by_ablation: dict[str, dict] = {}
    for mode in ablations:
        pairs = []
        t0 = time.monotonic()
        for span, idx in active_spans:
            pred = translate_features(
                model,
                tokenizer,
                feats_all[idx],
                device,
                max_frames=int(cfg.get("max_len", 1024)),
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
                ablate_visual=mode,
            )
            pairs.append({
                "start_s": span["start_s"],
                "end_s": span["end_s"],
                "reference": span["text"],
                "prediction": pred,
                "token_f1": round(_token_f1_overlap(pred, span["text"]), 4),
            })
        elapsed = time.monotonic() - t0
        metrics = _score_pairs(pairs)
        metrics["elapsed_s"] = round(elapsed, 2)
        by_ablation[mode] = {"metrics": metrics, "pairs": pairs, "unmatched_preds": []}
        sm = metrics["stream"]
        print(
            f"  [{name}] {mode:7s}: n={metrics['num_examples']}/{len(ref_spans)}  "
            f"BLEU-4={metrics['bleu']:.2f}  BLEU-1={metrics['bleu_1']:.2f}  "
            f"WER={metrics['wer']*100:.1f}%  tokF1={metrics['mean_token_f1']*100:.1f}%  "
            f"lenR={metrics['length_ratio']:.2f}  uniq={metrics['unique_preds']}  "
            f"| stream WER={sm['wer']*100:.1f}% B4={sm['bleu']:.2f}  ({elapsed:.1f}s)",
            flush=True,
        )
    return {
        "name": name,
        "mode": "model",
        "total_ref_spans": len(ref_spans),
        "skipped_spans": skipped_spans,
        "span_filter": f"min_hand_frac={min_hand_frac:.2f}",
        "ablations": by_ablation,
    }


def _extract_or_load_features(entry: dict, target_fps: float, device_str: str):
    if entry.get("features"):
        with np.load(entry["features"], allow_pickle=False) as d:
            kpts = np.asarray(d["keypoints"], dtype=np.float32)
            scores = np.asarray(d["scores"], dtype=np.float32)
            times = np.asarray(d["times"], dtype=np.float64)
            if "features" in d.files:
                feats = np.asarray(d["features"], dtype=np.float32)
            else:
                from rtmpose_features import frame_features

                feats = frame_features(kpts, scores)
        return feats, scores, times

    import cv2
    from rtmlib import Wholebody
    from rtmpose_features import frame_features, select_primary_person

    video_path = Path(entry["video"])
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    stride = max(1, round(src_fps / target_fps))
    wb = Wholebody(
        to_openpose=False,
        mode="lightweight",
        backend="onnxruntime",
        device="cuda" if device_str == "cuda" else "cpu",
    )
    kpts_l, scores_l, times_l = [], [], []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                H, W = frame.shape[:2]
                rk, rs = wb(frame)
                kp, sc = select_primary_person(rk, rs)
                kpts_l.append(kp / np.array([W, H], dtype=np.float32)[None])
                scores_l.append(sc)
                times_l.append(idx / src_fps)
            idx += 1
    finally:
        cap.release()
    kpts_arr = np.stack(kpts_l, axis=0)
    scores_arr = np.stack(scores_l, axis=0)
    times_arr = np.asarray(times_l, dtype=np.float64)
    return frame_features(kpts_arr, scores_arr), scores_arr, times_arr


def _write_markdown_report(out_path: Path, results: list[dict], corpus: dict) -> None:
    lines = ["# ASL Video vs. Subtitle Evaluation Report", ""]
    lines.append(
        "| Video | Mode | Ablation | Spans (used/total) | Filter | "
        "BLEU-4 | BLEU-1 | WER | Tok-F1 | Len ratio | Unique | Unmatched | Stream WER | Stream B4 |"
    )
    lines.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for res in results:
        total = res.get("total_ref_spans")
        filt = res.get("span_filter", "none")
        for mode, block in res["ablations"].items():
            m = block["metrics"]
            sm = m["stream"]
            span_col = f"{m['num_examples']}/{total}" if total is not None else str(m["num_examples"])
            lines.append(
                f"| {res['name']} | {res['mode']} | {mode} | {span_col} | {filt} | "
                f"{m['bleu']:.2f} | {m['bleu_1']:.2f} | {m['wer']*100:.1f}% | "
                f"{m['mean_token_f1']*100:.1f}% | {m['length_ratio']:.2f} | "
                f"{m['unique_preds']} | {m['unmatched_pred_count']} ({m['unmatched_pred_words']}w) | "
                f"{sm['wer']*100:.1f}% | {sm['bleu']:.2f} |"
            )
    if corpus:
        lines.extend(["", "## Corpus-wide aggregate", ""])
        for mode, m in corpus.items():
            sm = m["stream"]
            lines.append(
                f"- **{mode}**: n={m['num_examples']}, BLEU-4=`{m['bleu']:.2f}`, "
                f"BLEU-1=`{m['bleu_1']:.2f}`, WER=`{m['wer']*100:.1f}%`, "
                f"Tok-F1=`{m['mean_token_f1']*100:.1f}%`, "
                f"unmatched=`{m['unmatched_pred_count']}` ({m['unmatched_pred_words']}w), "
                f"stream WER=`{sm['wer']*100:.1f}%`, stream B4=`{sm['bleu']:.2f}`"
            )
    for res in results:
        real = res["ablations"].get("none") or next(iter(res["ablations"].values()))
        ranked = sorted(real["pairs"], key=lambda p: p["token_f1"], reverse=True)
        lines.extend(["", f"## {res['name']} — best & worst segments", ""])
        if res.get("skipped_spans"):
            lines.append(
                f"> Skipped **{len(res['skipped_spans'])}/{res['total_ref_spans']}** "
                f"reference spans due to `{res['span_filter']}`."
            )
            lines.append("")
        lines.extend(["### Top 5 matches", ""])
        for p in ranked[:5]:
            lines.append(
                f"- `[{_fmt_time(p['start_s'])}-{_fmt_time(p['end_s'])}]` "
                f"(F1={p['token_f1']*100:.0f}%)  \n"
                f"  - **PRED:** {p['prediction']}  \n"
                f"  - **REF:**  {p['reference']}"
            )
        bottom = ranked[5:][-5:]
        if bottom:
            lines.extend(["", f"### Bottom {len(bottom)} misses", ""])
            for p in bottom:
                lines.append(
                    f"- `[{_fmt_time(p['start_s'])}-{_fmt_time(p['end_s'])}]` "
                    f"(F1={p['token_f1']*100:.0f}%)  \n"
                    f"  - **PRED:** {p['prediction']}  \n"
                    f"  - **REF:**  {p['reference']}"
                )
        unmatched = real.get("unmatched_preds") or []
        if unmatched:
            lines.extend(["", f"### Unmatched predictions ({len(unmatched)})", ""])
            for u in unmatched[:15]:
                lines.append(
                    f"- `[{_fmt_time(u['start_s'])}-{_fmt_time(u['end_s'])}]` "
                    f"({u['word_count']}w) {u['text']}"
                )
            if len(unmatched) > 15:
                lines.append(f"- ... ({len(unmatched) - 15} more in `summary.json`)")
    lines.extend([
        "",
        "> **Alignment note:** Per-span BLEU/WER assigns each predicted cue to its "
        "single max-overlap reference span, so differing segment boundaries can leave "
        "adjacent spans empty. **Stream WER / Stream B4** concatenates the full "
        "timeline (including unmatched predictions) and is invariant to segmentation.",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default="", help="JSON list of {name, subtitles, features|video|pred_srt}")
    parser.add_argument("--name", default="video")
    parser.add_argument("--video", default="")
    parser.add_argument("--features", default="")
    parser.add_argument("--pred-srt", default="")
    parser.add_argument("--subtitles", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--t5-model", default="google-t5/t5-base")
    parser.add_argument("--ablations", default="none,zero,shuffle")
    parser.add_argument("--max-seg-s", type=float, default=10.0)
    parser.add_argument("--min-seg-s", type=float, default=1.0)
    parser.add_argument("--min-hand-frac", type=float, default=0.25)
    parser.add_argument("--target-fps", type=float, default=12.0)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/subtitle_eval")
    args = parser.parse_args(argv)

    ensure_metrics_available()
    if args.manifest:
        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        if not args.subtitles or not (args.pred_srt or args.features or args.video):
            parser.error("provide --manifest OR (--subtitles and one of --pred-srt, --features, --video)")
        entries = [{
            "name": args.name,
            "subtitles": args.subtitles,
            "pred_srt": args.pred_srt or None,
            "features": args.features or None,
            "video": args.video or None,
        }]

    ablations = [a.strip() for a in args.ablations.split(",") if a.strip()]
    needs_model = any(not e.get("pred_srt") for e in entries)
    model = tokenizer = cfg = device = None
    if needs_model:
        if not args.checkpoint:
            parser.error("--checkpoint is required when evaluating from --video or --features")
        import torch
        from mogloss_translator import load_mogloss_translator

        device = torch.device(
            "cuda" if (args.device == "auto" and torch.cuda.is_available())
            else args.device if args.device != "auto" else "cpu"
        )
        model, tokenizer, cfg = load_mogloss_translator(args.checkpoint, device, t5_name=args.t5_model)

    results: list[dict] = []
    for entry in entries:
        name = entry["name"]
        raw_ref = parse_subtitles(entry["subtitles"])
        ref_spans = merge_cues(raw_ref, max_seg_s=args.max_seg_s, min_seg_s=args.min_seg_s)
        print(f"Video '{name}': {len(raw_ref)} raw cues -> {len(ref_spans)} merged spans", flush=True)

        if entry.get("pred_srt"):
            pred_cues = parse_subtitles(entry["pred_srt"])
            skipped_spans: list[dict] = []
            scored_spans = ref_spans
            span_filter = "none"
            if entry.get("features") and args.min_hand_frac > 0.0:
                with np.load(entry["features"], allow_pickle=False) as d:
                    scores_arr = np.asarray(d["scores"], dtype=np.float32)
                    times_arr = np.asarray(d["times"], dtype=np.float64)
                active, skipped_spans = _filter_spans_by_hands(
                    scores_arr, times_arr, ref_spans, args.min_hand_frac
                )
                scored_spans = [s for s, _ in active]
                span_filter = f"min_hand_frac={args.min_hand_frac:.2f}"
                if skipped_spans:
                    print(
                        f"  [{name}] span filter ({span_filter}): "
                        f"kept {len(scored_spans)}/{len(ref_spans)} spans "
                        f"(skipped {len(skipped_spans)} low-hand/short spans)",
                        flush=True,
                    )
            pairs, unmatched = align_pred_srt_with_unmatched(pred_cues, scored_spans)
            for p in pairs:
                p["token_f1"] = round(_token_f1_overlap(p["prediction"], p["reference"]), 4)
            metrics = _score_pairs(pairs, unmatched_preds=unmatched)
            sm = metrics["stream"]
            print(
                f"  [{name}] pred_srt: n={metrics['num_examples']}/{len(ref_spans)}  "
                f"BLEU-4={metrics['bleu']:.2f}  BLEU-1={metrics['bleu_1']:.2f}  "
                f"WER={metrics['wer']*100:.1f}%  tokF1={metrics['mean_token_f1']*100:.1f}%  "
                f"lenR={metrics['length_ratio']:.2f}  unmatched={metrics['unmatched_pred_count']} "
                f"({metrics['unmatched_pred_words']}w)  "
                f"| stream WER={sm['wer']*100:.1f}% B4={sm['bleu']:.2f}",
                flush=True,
            )
            res = {
                "name": name,
                "mode": "pred_srt",
                "total_ref_spans": len(ref_spans),
                "skipped_spans": skipped_spans,
                "span_filter": span_filter,
                "ablations": {
                    "none": {"metrics": metrics, "pairs": pairs, "unmatched_preds": unmatched}
                },
            }
        else:
            feats, scores, times = _extract_or_load_features(entry, args.target_fps, device.type)
            res = _evaluate_one_model(
                name, feats, scores, times, ref_spans, model, tokenizer, cfg, device,
                ablations=ablations,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                repetition_penalty=args.repetition_penalty,
                min_hand_frac=args.min_hand_frac,
            )
        results.append(res)

    corpus_metrics = _aggregate_corpus_metrics(results) if len(results) > 1 else {}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"
    summary_path.write_text(
        json.dumps({"corpus": corpus_metrics, "videos": results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(report_path, results, corpus_metrics)
    print(f"Saved {summary_path} and {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
