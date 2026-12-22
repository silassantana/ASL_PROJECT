#!/usr/bin/env python3
"""First-pass metadata triage & provenance audit for youtube_asl_video_ids.txt.

Uses the **official YouTube Data API v3** ``videos.list`` endpoint (50 IDs per
request; ~222 quota units for all 11,096 IDs, well within the 10,000/day free
quota). Never downloads videos, never scrapes webpages, and never touches
anti-bot gates.

Important scope limits:
- ``cc_candidate`` means **only** public, non-kids, non-age-restricted, and
  flagged ``creativeCommon`` by YouTube. It is a **candidate pool for legal
  review**, not a completed chain-of-title clearance.
- ``yt_caption_flag`` is YouTube's coarse ``contentDetails.caption`` boolean;
  it does **not** verify caption provenance (human vs auto vs official CC-BY
  release).
- ``--build-splits`` produces a **draft** cluster-disjoint split (grouped by
  ``channel_id`` plus optional ``--signer-map``); it does not stratify by
  style/lighting/duration and warns if cluster minimums (<20 test, <15 val) are
  not met.

Outputs in ``--out-dir``:
- ``audit_manifest.jsonl`` — one provenance record per video ID
- ``summary.json``         — counts, hours, top CC candidate channels, manifest SHA-256
- ``report.md``            — concise markdown summary
- Optional ``splits/``     — draft cluster-disjoint 80/10/10 lists (``--build-splits``)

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
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://www.googleapis.com/youtube/v3/videos"
BATCH_SIZE = 50
MIN_TEST_CLUSTERS = 20
MIN_VAL_CLUSTERS = 15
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


def load_signer_map(path: str | Path | None) -> dict[str, str]:
    """Load an optional ``channel_id -> signer_cluster_id`` JSON mapping."""
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"signer map must be a JSON object, got {type(data).__name__}")
    return {str(k): str(v) for k, v in data.items()}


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
            "age_restricted": False,
            "region_restricted": False,
            "yt_caption_flag": False,
            "caption_provenance": "none",
            "duration_s": 0,
            "language": "",
            "audited_at_utc": audited_at_utc,
            "pool": "excluded",
            "reason": "missing_or_unavailable",
        }

    snippet = item.get("snippet") or {}
    status = item.get("status") or {}
    content = item.get("contentDetails") or {}
    rating = content.get("contentRating") or {}

    privacy = str(status.get("privacyStatus") or "")
    yt_license = str(status.get("license") or "")
    made_for_kids = status.get("madeForKids")
    age_restricted = str(rating.get("ytRating") or "") == "ytAgeRestricted"
    region_restricted = bool(content.get("regionRestriction"))
    yt_caption_flag = str(content.get("caption") or "").lower() == "true"
    caption_provenance = "unverified_yt_flag" if yt_caption_flag else "none"
    duration_s = parse_iso_duration(content.get("duration"))
    language = str(snippet.get("defaultLanguage") or snippet.get("defaultAudioLanguage") or "")

    if privacy != "public":
        pool = "excluded"
        reason = f"privacy_{privacy or 'unknown'}"
    elif made_for_kids is True:
        pool = "excluded"
        reason = "made_for_kids"
    elif age_restricted:
        pool = "excluded"
        reason = "age_restricted"
    elif yt_license == "creativeCommon":
        pool = "cc_candidate"
        reason = "public_cc_by_needs_legal_review"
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
        "age_restricted": age_restricted,
        "region_restricted": region_restricted,
        "yt_caption_flag": yt_caption_flag,
        "caption_provenance": caption_provenance,
        "duration_s": duration_s,
        "language": language,
        "audited_at_utc": audited_at_utc,
        "pool": pool,
        "reason": reason,
    }


def _build_api_request(video_ids: list[str], api_key: str) -> urllib.request.Request:
    """Build a YouTube Data API v3 request keeping the key in the header (not the URL)."""
    params = urllib.parse.urlencode({
        "part": "snippet,status,contentDetails",
        "id": ",".join(video_ids),
        "maxResults": str(len(video_ids)),
    })
    return urllib.request.Request(
        f"{API_URL}?{params}",
        headers={
            "Accept": "application/json",
            "X-goog-api-key": api_key,
        },
    )


def fetch_batch_api(video_ids: list[str], api_key: str, *, timeout_s: float = 30.0) -> dict[str, dict]:
    """Fetch metadata for up to 50 video IDs via YouTube Data API v3."""
    req = _build_api_request(video_ids, api_key)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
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


def build_cluster_disjoint_splits(
    rows: list[dict],
    *,
    signer_map: dict[str, str] | None = None,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    require_yt_caption_flag: bool = False,
) -> dict:
    """Partition ``cc_candidate`` videos into **draft** cluster-disjoint train/val/test.

    Groups by ``signer_map.get(channel_id, channel_id)`` so known multi-channel
    creators stay in one split. Not stratified by style/lighting/duration and
    not a final legal-clearance lock.
    """
    smap = signer_map or {}
    eligible = [
        r for r in rows
        if r.get("pool") == "cc_candidate"
        and r.get("channel_id")
        and (not require_yt_caption_flag or r.get("yt_caption_flag"))
    ]
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for r in eligible:
        cluster = smap.get(r["channel_id"], r["channel_id"])
        by_cluster[cluster].append(r)

    clusters = sorted(by_cluster)
    rng = random.Random(int(seed))
    rng.shuffle(clusters)

    n_cl = len(clusters)
    n_test = max(1, round(n_cl * (1.0 - train_frac - val_frac))) if n_cl >= 3 else 0
    n_val = max(1, round(n_cl * val_frac)) if n_cl >= 3 else 0
    if n_test + n_val >= n_cl and n_cl >= 3:
        n_test = 1
        n_val = 1

    test_cl = set(clusters[:n_test])
    val_cl = set(clusters[n_test : n_test + n_val])
    train_cl = set(clusters[n_test + n_val :])

    assert train_cl.isdisjoint(val_cl)
    assert train_cl.isdisjoint(test_cl)
    assert val_cl.isdisjoint(test_cl)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    hours: dict[str, float] = {"train": 0.0, "val": 0.0, "test": 0.0}
    cl_counts: dict[str, int] = {"train": len(train_cl), "val": len(val_cl), "test": len(test_cl)}

    for cluster, cl_rows in by_cluster.items():
        name = "test" if cluster in test_cl else "val" if cluster in val_cl else "train"
        for r in sorted(cl_rows, key=lambda x: x["video_id"]):
            splits[name].append(r["video_id"])
            hours[name] += float(r.get("duration_s", 0)) / 3600.0

    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])

    warnings: list[str] = [
        "Draft split only: not stratified by style/lighting/duration and not final chain-of-title clearance."
    ]
    if cl_counts["test"] < MIN_TEST_CLUSTERS:
        warnings.append(
            f"test has {cl_counts['test']} clusters (< minimum {MIN_TEST_CLUSTERS} required by audit spec)."
        )
    if cl_counts["val"] < MIN_VAL_CLUSTERS:
        warnings.append(
            f"val has {cl_counts['val']} clusters (< minimum {MIN_VAL_CLUSTERS} required by audit spec)."
        )
    if not smap:
        warnings.append(
            "No --signer-map supplied; grouped by channel_id only (multi-channel signers may still overlap)."
        )

    return {
        "seed": int(seed),
        "status": "draft",
        "used_signer_map": bool(smap),
        "require_yt_caption_flag": bool(require_yt_caption_flag),
        "warnings": warnings,
        "splits": splits,
        "stats": {
            name: {
                "videos": len(splits[name]),
                "clusters": cl_counts[name],
                "hours": round(hours[name], 2),
            }
            for name in ("train", "val", "test")
        },
    }


# Backwards-compatible alias
build_channel_disjoint_splits = build_cluster_disjoint_splits


def summarize_audit(rows: list[dict], manifest_sha256: str) -> dict:
    pool_counts = Counter(r["pool"] for r in rows)
    pool_hours: dict[str, float] = defaultdict(float)
    pool_channels: dict[str, set[str]] = defaultdict(set)
    reason_counts = Counter(r["reason"] for r in rows)
    cc_caption_flag_videos = 0
    cc_caption_flag_hours = 0.0
    cc_region_restricted = 0
    cc_ch_hours: dict[str, float] = defaultdict(float)
    cc_ch_title: dict[str, str] = {}
    cc_ch_vids: Counter[str] = Counter()

    for r in rows:
        pool = r["pool"]
        hrs = float(r.get("duration_s", 0)) / 3600.0
        pool_hours[pool] += hrs
        if r.get("channel_id"):
            pool_channels[pool].add(r["channel_id"])
        if pool == "cc_candidate":
            if r.get("yt_caption_flag"):
                cc_caption_flag_videos += 1
                cc_caption_flag_hours += hrs
            if r.get("region_restricted"):
                cc_region_restricted += 1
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
            for pool in ("cc_candidate", "research_only", "excluded")
        },
        "cc_candidate_with_yt_caption_flag": {
            "videos": cc_caption_flag_videos,
            "hours": round(cc_caption_flag_hours, 2),
            "note": "YouTube API flag only; does not verify human/CC-BY caption provenance.",
        },
        "cc_candidate_region_restricted": cc_region_restricted,
        "reasons": dict(reason_counts.most_common()),
        "top_cc_candidate_channels": top_cc,
    }


def _write_markdown_report(path: Path, summary: dict, split_info: dict | None) -> None:
    lines = [
        "# YouTube-ASL First-Pass Metadata Triage Report",
        "",
        f"- **Total audited IDs:** `{summary['total_audited']}`",
        f"- **Manifest SHA-256:** `{summary['manifest_sha256']}`",
        "",
        "> **Scope notice:** `cc_candidate` indicates **only** public, non-kids, "
        "non-age-restricted videos flagged `creativeCommon` by YouTube. It is **not** "
        "a completed chain-of-title clearance, and `yt_caption_flag` does **not** "
        "verify caption provenance.",
        "",
        "| Pool | Videos | Channels | Hours |",
        "|---|---:|---:|---:|",
    ]
    for pool in ("cc_candidate", "research_only", "excluded"):
        p = summary["pools"][pool]
        lines.append(f"| `{pool}` | {p['videos']} | {p['channels']} | {p['hours']:.1f} |")
    cc_cap = summary["cc_candidate_with_yt_caption_flag"]
    lines.extend([
        "",
        f"- **`cc_candidate` with unverified `yt_caption_flag`:** `{cc_cap['videos']}` videos (`{cc_cap['hours']:.1f}` h)",
        f"- **`cc_candidate` with region restrictions:** `{summary['cc_candidate_region_restricted']}` videos",
        "",
        "## Top `cc_candidate` channels (by hours)",
        "",
        "| Channel ID | Title | Videos | Hours |",
        "|---|---|---:|---:|",
    ])
    for ch in summary["top_cc_candidate_channels"]:
        lines.append(f"| `{ch['channel_id']}` | {ch['channel_title']} | {ch['videos']} | {ch['hours']:.1f} |")
    if split_info:
        lines.extend([
            "",
            "## Draft cluster-disjoint splits (`cc_candidate`)",
            "",
            "| Split | Videos | Clusters | Hours |",
            "|---|---:|---:|---:|",
        ])
        for name in ("train", "val", "test"):
            st = split_info["stats"][name]
            lines.append(f"| `{name}` | {st['videos']} | {st['clusters']} | {st['hours']:.1f} |")
        if split_info.get("warnings"):
            lines.extend(["", "**Draft split warnings:**"])
            for w in split_info["warnings"]:
                lines.append(f"- {w}")
    lines.extend([
        "",
        "> **Reminder:** Cross-check caption provenance against the official YouTube-ASL "
        "annotation release, retain attribution metadata for `CC BY` videos, honor creator "
        "opt-outs, and complete legal review before commercial training.",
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
    signer_map_path: str | Path | None = None,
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
        smap = load_signer_map(signer_map_path)
        split_info = build_cluster_disjoint_splits(
            done_rows,
            signer_map=smap,
            seed=seed,
            require_yt_caption_flag=require_captions,
        )
        sp_dir = out / "splits"
        sp_dir.mkdir(parents=True, exist_ok=True)
        for name, vids in split_info["splits"].items():
            (sp_dir / f"{name}_ids.txt").write_text("\n".join(vids) + ("\n" if vids else ""), encoding="utf-8")
        (sp_dir / "split_manifest.json").write_text(
            json.dumps({k: v for k, v in split_info.items() if k != "splits"}, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["draft_splits"] = {
            "status": split_info["status"],
            "stats": split_info["stats"],
            "warnings": split_info["warnings"],
        }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown_report(out / "report.md", summary, split_info)
    print(f"Saved {manifest_path}, {out / 'summary.json'}, and {out / 'report.md'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", default="youtube_asl_video_ids.txt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--api-key",
        default="",
        help="Deprecated (shows in shell/process logs); prefer YOUTUBE_API_KEY env var",
    )
    parser.add_argument("--limit", type=int, default=0, help="Audit only the first N IDs (0 = all)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sleep-s", type=float, default=0.05)
    parser.add_argument("--build-splits", action="store_true")
    parser.add_argument("--signer-map", default="", help="Optional JSON {channel_id: signer_cluster_id}")
    parser.add_argument("--require-captions", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.api_key:
        print(
            "[warning] --api-key exposes secrets in shell/process logs; prefer YOUTUBE_API_KEY env var.",
            flush=True,
        )
    api_key = os.environ.get("YOUTUBE_API_KEY", "") or args.api_key
    if not api_key:
        parser.error("set YOUTUBE_API_KEY env var (official YouTube Data API v3 key)")

    summary = run_audit(
        args.ids,
        args.out_dir,
        api_key=api_key,
        limit=args.limit,
        resume=args.resume,
        sleep_s=args.sleep_s,
        build_splits=args.build_splits,
        signer_map_path=args.signer_map or None,
        seed=args.seed,
        require_captions=args.require_captions,
    )
    for pool in ("cc_candidate", "research_only", "excluded"):
        p = summary["pools"][pool]
        print(f"  {pool:20s}: {p['videos']:5d} videos | {p['channels']:4d} channels | {p['hours']:7.1f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
