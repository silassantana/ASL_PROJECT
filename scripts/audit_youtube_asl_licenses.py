#!/usr/bin/env python3
"""Metadata-only license & provenance audit for youtube_asl_video_ids.txt.

Uses the **official YouTube Data API v3** ``videos.list`` endpoint (50 IDs per
request; ~222 quota units for all 11,096 IDs, well within the 10,000/day free
quota). Never downloads videos, never scrapes webpages, and never touches
anti-bot gates.

Outputs in ``--out-dir``:
- ``audit_manifest.jsonl`` — one provenance record per video ID
- ``summary.json``         — counts, hours, top CC BY channels, manifest SHA-256
- ``report.md``            — concise markdown summary
- Optional ``splits/``     — deterministic channel-disjoint 80/10/10 lists over
                             ``commercial_eligible`` videos (``--build-splits``)

Example:
    export YOUTUBE_API_KEY="AIza..."
    python scripts/audit_youtube_asl_licenses.py \
      --ids youtube_asl_video_ids.txt \
      --out-dir /path/to/youtube_asl_audit \
      --build-splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH_SIZE = 50
_ISO_DUR_RE = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


def parse_iso_duration(value: str | None) -> int:
    """Convert an ISO-8601 duration string (e.g. ``PT1H2M3S``) to integer seconds."""
    if not value:
        return 0
    m = _ISO_DUR_RE.match(value.strip())
    if not m:
        return 0
    days, hours, mins, secs = (int(g) if g else 0 for g in m.groups())
    return days * 86400 + hours * 3600 + mins * 60 + secs


def load_video_ids(path: str | Path) -> list[str]:
    """Read unique non-empty, non-comment YouTube video IDs preserving file order."""
    seen: set[str] = set()
    ids: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        vid = raw.strip()
        if not vid or vid.startswith("#"):
            continue
        if vid not in seen:
            seen.add(vid)
            ids.append(vid)
    return ids


def classify_video_item(video_id: str, item: dict | None, audited_at_utc: str) -> dict:
    """Map one YouTube API ``videos.list`` item (or ``None`` if absent) to an audit row."""
    if item is None:
        return {
            "video_id": video_id,
            "channel_id": "",
            "channel_title": "",
            "title": "",
            "license": "",
            "privacy_status": "missing",
            "made_for_kids": None,
            "has_caption": False,
            "duration_s": 0,
            "language": "",
            "audited_at_utc": audited_at_utc,
            "pool": "excluded",
            "reason": "missing_or_unavailable",
        }

    snippet = item.get("snippet") or {}
    status = item.get("status") or {}
    content = item.get("contentDetails") or {}

    privacy = str(status.get("privacyStatus") or "")
    yt_license = str(status.get("license") or "")
    made_for_kids = status.get("madeForKids")
    has_caption = str(content.get("caption") or "").lower() == "true"
    duration_s = parse_iso_duration(content.get("duration"))
    language = str(snippet.get("defaultLanguage") or snippet.get("defaultAudioLanguage") or "")

    if privacy != "public":
        pool = "excluded"
        reason = f"privacy_{privacy or 'unknown'}"
    elif yt_license == "creativeCommon":
        pool = "commercial_eligible"
        reason = "public_cc_by"
    elif yt_license == "youtube":
        pool = "research_only"
        reason = "standard_youtube_license"
    else:
        pool = "excluded"
        reason = f"license_{yt_license or 'unknown'}"

    return {
        "video_id": video_id,
        "channel_id": str(snippet.get("channelId") or ""),
        "channel_title": str(snippet.get("channelTitle") or ""),
        "title": str(snippet.get("title") or ""),
        "license": yt_license,
        "privacy_status": privacy,
        "made_for_kids": made_for_kids,
        "has_caption": has_caption,
        "duration_s": duration_s,
        "language": language,
        "audited_at_utc": audited_at_utc,
        "pool": pool,
        "reason": reason,
    }


def fetch_batch_api(video_ids: list[str], api_key: str, *, timeout_s: float = 30.0) -> dict[str, dict]:
    """Fetch metadata for up to 50 video IDs via YouTube Data API v3."""
    params = urllib.parse.urlencode({
        "part": "snippet,status,contentDetails",
        "id": ",".join(video_ids),
        "maxResults": str(len(video_ids)),
        "key": api_key,
    })
    url = f"{API_URL}?{params}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        # Never leak API key in error output
        body = body.replace(api_key, "<REDACTED>")
        raise RuntimeError(f"YouTube API HTTP {exc.code}: {body}") from exc
    out: dict[str, dict] = {}
    for item in payload.get("items") or []:
        vid = item.get("id")
        if vid:
            out[str(vid)] = item
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_channel_disjoint_splits(
    rows: list[dict],
    *,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    require_captions: bool = False,
) -> dict:
    """Partition ``commercial_eligible`` videos into channel-disjoint train/val/test."""
    eligible = [
        r for r in rows
        if r.get("pool") == "commercial_eligible"
        and r.get("channel_id")
        and (not require_captions or r.get("has_caption"))
    ]
    by_channel: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        by_channel[r["channel_id"]].append(r)

    channels = sorted(by_channel)
    rng = random.Random(int(seed))
    rng.shuffle(channels)

    n_ch = len(channels)
    n_test = max(1, round(n_ch * (1.0 - train_frac - val_frac))) if n_ch >= 3 else 0
    n_val = max(1, round(n_ch * val_frac)) if n_ch >= 3 else 0
    if n_test + n_val >= n_ch and n_ch >= 3:
        n_test = 1
        n_val = 1

    test_ch = set(channels[:n_test])
    val_ch = set(channels[n_test : n_test + n_val])
    train_ch = set(channels[n_test + n_val :])

    assert train_ch.isdisjoint(val_ch)
    assert train_ch.isdisjoint(test_ch)
    assert val_ch.isdisjoint(test_ch)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    hours: dict[str, float] = {"train": 0.0, "val": 0.0, "test": 0.0}
    ch_counts: dict[str, int] = {"train": len(train_ch), "val": len(val_ch), "test": len(test_ch)}

    for ch_id, ch_rows in by_channel.items():
        name = "test" if ch_id in test_ch else "val" if ch_id in val_ch else "train"
        for r in sorted(ch_rows, key=lambda x: x["video_id"]):
            splits[name].append(r["video_id"])
            hours[name] += float(r.get("duration_s", 0)) / 3600.0

    # Double-check zero video ID overlap
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])

    return {
        "seed": int(seed),
        "require_captions": bool(require_captions),
        "splits": splits,
        "stats": {
            name: {
                "videos": len(splits[name]),
                "channels": ch_counts[name],
                "hours": round(hours[name], 2),
            }
            for name in ("train", "val", "test")
        },
    }


def summarize_audit(rows: list[dict], manifest_sha256: str) -> dict:
    pool_counts = Counter(r["pool"] for r in rows)
    pool_hours: dict[str, float] = defaultdict(float)
    pool_channels: dict[str, set[str]] = defaultdict(set)
    reason_counts = Counter(r["reason"] for r in rows)
    cc_captioned_videos = 0
    cc_captioned_hours = 0.0
    cc_made_for_kids = 0
    cc_ch_hours: dict[str, float] = defaultdict(float)
    cc_ch_title: dict[str, str] = {}
    cc_ch_vids: Counter[str] = Counter()

    for r in rows:
        pool = r["pool"]
        hrs = float(r.get("duration_s", 0)) / 3600.0
        pool_hours[pool] += hrs
        if r.get("channel_id"):
            pool_channels[pool].add(r["channel_id"])
        if pool == "commercial_eligible":
            if r.get("has_caption"):
                cc_captioned_videos += 1
                cc_captioned_hours += hrs
            if r.get("made_for_kids") is True:
                cc_made_for_kids += 1
            cid = r.get("channel_id") or "unknown"
            cc_ch_hours[cid] += hrs
            cc_ch_vids[cid] += 1
            cc_ch_title[cid] = r.get("channel_title") or ""

    top_cc = [
        {
            "channel_id": cid,
            "channel_title": cc_ch_title.get(cid, ""),
            "videos": int(cc_ch_vids[cid]),
            "hours": round(hrs, 2),
        }
        for cid, hrs in sorted(cc_ch_hours.items(), key=lambda kv: kv[1], reverse=True)[:15]
    ]

    return {
        "total_audited": len(rows),
        "manifest_sha256": manifest_sha256,
        "pools": {
            pool: {
                "videos": int(pool_counts.get(pool, 0)),
                "channels": len(pool_channels.get(pool, set())),
                "hours": round(pool_hours.get(pool, 0.0), 2),
            }
            for pool in ("commercial_eligible", "research_only", "excluded")
        },
        "cc_by_with_captions": {
            "videos": cc_captioned_videos,
            "hours": round(cc_captioned_hours, 2),
        },
        "cc_by_made_for_kids": cc_made_for_kids,
        "reasons": dict(reason_counts.most_common()),
        "top_cc_by_channels": top_cc,
    }


def _write_markdown_report(path: Path, summary: dict, split_info: dict | None) -> None:
    lines = [
        "# YouTube-ASL License & Provenance Audit Report",
        "",
        f"- **Total audited IDs:** `{summary['total_audited']}`",
        f"- **Manifest SHA-256:** `{summary['manifest_sha256']}`",
        "",
        "| Pool | Videos | Channels | Hours |",
        "|---|---:|---:|---:|",
    ]
    for pool in ("commercial_eligible", "research_only", "excluded"):
        p = summary["pools"][pool]
        lines.append(f"| `{pool}` | {p['videos']} | {p['channels']} | {p['hours']:.1f} |")
    cc_cap = summary["cc_by_with_captions"]
    lines.extend([
        "",
        f"- **CC BY with caption track flagged:** `{cc_cap['videos']}` videos (`{cc_cap['hours']:.1f}` h)",
        f"- **CC BY flagged `madeForKids=True`:** `{summary['cc_by_made_for_kids']}` videos",
        "",
        "## Top CC BY channels (by hours)",
        "",
        "| Channel ID | Title | Videos | Hours |",
        "|---|---|---:|---:|",
    ])
    for ch in summary["top_cc_by_channels"]:
        lines.append(f"| `{ch['channel_id']}` | {ch['channel_title']} | {ch['videos']} | {ch['hours']:.1f} |")
    if split_info:
        lines.extend(["", "## Channel-disjoint splits (`commercial_eligible`)", "", "| Split | Videos | Channels | Hours |", "|---|---:|---:|---:|"])
        for name in ("train", "val", "test"):
            st = split_info["stats"][name]
            lines.append(f"| `{name}` | {st['videos']} | {st['channels']} | {st['hours']:.1f} |")
    lines.extend([
        "",
        "> **Reminder:** Attribution metadata must be retained for every `CC BY` video used commercially. "
        "Review `madeForKids`, creator opt-outs, and final chain of title with counsel before shipping.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(
    ids_path: str | Path,
    out_dir: str | Path,
    *,
    api_key: str,
    limit: int = 0,
    resume: bool = False,
    sleep_s: float = 0.05,
    build_splits: bool = False,
    seed: int = 42,
    require_captions: bool = False,
    fetcher=fetch_batch_api,
) -> dict:
    all_ids = load_video_ids(ids_path)
    if limit > 0:
        all_ids = all_ids[:limit]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "audit_manifest.jsonl"

    done_rows: list[dict] = []
    done_ids: set[str] = set()
    if resume and manifest_path.is_file():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                done_rows.append(row)
                done_ids.add(row["video_id"])
        print(f"Resuming: {len(done_ids)} videos already audited", flush=True)

    pending = [vid for vid in all_ids if vid not in done_ids]
    print(f"Auditing {len(pending)}/{len(all_ids)} IDs (~{(len(pending) + BATCH_SIZE - 1) // BATCH_SIZE} API quota units)", flush=True)

    mode = "a" if (resume and manifest_path.is_file()) else "w"
    if mode == "w":
        done_rows = []
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(manifest_path, mode, encoding="utf-8") as f:
        for start in range(0, len(pending), BATCH_SIZE):
            batch = pending[start : start + BATCH_SIZE]
            items_by_id = fetcher(batch, api_key)
            for vid in batch:
                row = classify_video_item(vid, items_by_id.get(vid), now_utc)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_rows.append(row)
            f.flush()
            done_n = start + len(batch)
            if done_n % 500 == 0 or done_n == len(pending):
                print(f"  audited {done_n}/{len(pending)}", flush=True)
            if sleep_s > 0 and done_n < len(pending):
                time.sleep(sleep_s)

    summary = summarize_audit(done_rows, sha256_file(manifest_path))
    split_info = None
    if build_splits:
        split_info = build_channel_disjoint_splits(
            done_rows, seed=seed, require_captions=require_captions
        )
        sp_dir = out / "splits"
        sp_dir.mkdir(parents=True, exist_ok=True)
        for name, vids in split_info["splits"].items():
            (sp_dir / f"{name}_ids.txt").write_text("\n".join(vids) + ("\n" if vids else ""), encoding="utf-8")
        (sp_dir / "split_manifest.json").write_text(
            json.dumps({k: v for k, v in split_info.items() if k != "splits"}, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["splits"] = split_info["stats"]

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown_report(out / "report.md", summary, split_info)
    print(f"Saved {manifest_path}, {out / 'summary.json'}, and {out / 'report.md'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", default="youtube_asl_video_ids.txt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--api-key", default="", help="Defaults to YOUTUBE_API_KEY env var")
    parser.add_argument("--limit", type=int, default=0, help="Audit only the first N IDs (0 = all)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sleep-s", type=float, default=0.05)
    parser.add_argument("--build-splits", action="store_true")
    parser.add_argument("--require-captions", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    api_key = args.api_key or os.environ.get("YOUTUBE_API_KEY", "")
    if not api_key:
        parser.error("provide --api-key or set YOUTUBE_API_KEY (official YouTube Data API v3 key)")

    summary = run_audit(
        args.ids,
        args.out_dir,
        api_key=api_key,
        limit=args.limit,
        resume=args.resume,
        sleep_s=args.sleep_s,
        build_splits=args.build_splits,
        seed=args.seed,
        require_captions=args.require_captions,
    )
    for pool in ("commercial_eligible", "research_only", "excluded"):
        p = summary["pools"][pool]
        print(f"  {pool:20s}: {p['videos']:5d} videos | {p['channels']:4d} channels | {p['hours']:7.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
