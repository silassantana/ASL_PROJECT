"""Unit tests for scripts/audit_youtube_asl_licenses.py (no network / API key required)."""

from __future__ import annotations

import json

from scripts.audit_youtube_asl_licenses import (
    build_channel_disjoint_splits,
    classify_video_item,
    parse_iso_duration,
    run_audit,
)


def _mock_item(channel_id: str, license_name: str, *, privacy: str = "public", duration: str = "PT5M", caption: str = "true"):
    return {
        "snippet": {
            "channelId": channel_id,
            "channelTitle": f"Channel {channel_id}",
            "title": f"Video from {channel_id}",
            "defaultLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy,
            "license": license_name,
            "madeForKids": False,
        },
        "contentDetails": {
            "duration": duration,
            "caption": caption,
        },
    }


def test_parse_iso_duration():
    assert parse_iso_duration("PT45S") == 45
    assert parse_iso_duration("PT12M30S") == 750
    assert parse_iso_duration("PT1H2M3S") == 3723
    assert parse_iso_duration("P1DT1H") == 90000
    assert parse_iso_duration("") == 0


def test_classify_video_item_rules():
    ts = "2026-12-22T00:00:00+00:00"
    assert classify_video_item("v1", _mock_item("ch1", "creativeCommon"), ts)["pool"] == "commercial_eligible"
    assert classify_video_item("v2", _mock_item("ch1", "youtube"), ts)["pool"] == "research_only"
    assert classify_video_item("v3", _mock_item("ch1", "creativeCommon", privacy="unlisted"), ts)["pool"] == "excluded"
    assert classify_video_item("v4", None, ts)["pool"] == "excluded"


def test_run_audit_mocked_and_channel_disjoint_splits(tmp_path):
    ids = [f"vid_{i}" for i in range(60)]
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8")

    calls: list[int] = []

    def fake_fetcher(batch, api_key):
        calls.append(len(batch))
        out = {}
        for vid in batch:
            idx = int(vid.split("_")[1])
            if idx < 40:
                out[vid] = _mock_item(f"ch_{idx % 10}", "creativeCommon", duration="PT3M")
            elif idx < 50:
                out[vid] = _mock_item(f"ch_r_{idx}", "youtube", duration="PT2M")
            # idx 50..59 intentionally missing/deleted
        return out

    out_dir = tmp_path / "audit_out"
    summary = run_audit(
        ids_path,
        out_dir,
        api_key="DUMMY",
        sleep_s=0.0,
        build_splits=True,
        seed=7,
        fetcher=fake_fetcher,
    )
    assert calls == [50, 10]
    assert summary["total_audited"] == 60
    assert summary["pools"]["commercial_eligible"]["videos"] == 40
    assert summary["pools"]["commercial_eligible"]["channels"] == 10
    assert summary["pools"]["research_only"]["videos"] == 10
    assert summary["pools"]["excluded"]["videos"] == 10
    assert len(summary["manifest_sha256"]) == 64
    assert (out_dir / "report.md").is_file()

    rows = [json.loads(ln) for ln in (out_dir / "audit_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    ch_by_vid = {r["video_id"]: r["channel_id"] for r in rows}
    sp = {
        name: (out_dir / "splits" / f"{name}_ids.txt").read_text(encoding="utf-8").splitlines()
        for name in ("train", "val", "test")
    }
    assert sum(len(v) for v in sp.values()) == 40
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(sp[a]).isdisjoint(sp[b])
        assert {ch_by_vid[v] for v in sp[a]}.isdisjoint({ch_by_vid[v] for v in sp[b]})

    # Determinism check
    s1 = build_channel_disjoint_splits(rows, seed=7)
    s2 = build_channel_disjoint_splits(rows, seed=7)
    assert s1["splits"] == s2["splits"]
