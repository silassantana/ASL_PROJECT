"""Unit tests for scripts/audit_youtube_asl_licenses.py (no network / API key required)."""

from __future__ import annotations

import json

from scripts.audit_youtube_asl_licenses import (
    _build_api_request,
    build_cluster_disjoint_splits,
    classify_video_item,
    parse_iso_duration,
    run_audit,
)


def _mock_item(
    channel_id: str,
    license_name: str,
    *,
    privacy: str = "public",
    duration: str = "PT5M",
    caption: str = "true",
    made_for_kids: bool = False,
    age_restricted: bool = False,
    region_restricted: bool = False,
):
    content = {"duration": duration, "caption": caption}
    if age_restricted:
        content["contentRating"] = {"ytRating": "ytAgeRestricted"}
    if region_restricted:
        content["regionRestriction"] = {"blocked": ["US"]}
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
            "madeForKids": made_for_kids,
        },
        "contentDetails": content,
    }


def test_parse_iso_duration():
    assert parse_iso_duration("PT45S") == 45
    assert parse_iso_duration("PT12M30S") == 750
    assert parse_iso_duration("PT1H2M3S") == 3723
    assert parse_iso_duration("P1DT1H") == 90000
    assert parse_iso_duration("") == 0


def test_api_key_sent_in_header_not_url():
    req = _build_api_request(["abc", "def"], "SECRET_KEY_123")
    assert "SECRET_KEY_123" not in req.full_url
    assert req.get_header("X-goog-api-key") == "SECRET_KEY_123"


def test_classify_video_item_rules():
    ts = "2026-12-22T00:00:00+00:00"
    cc = classify_video_item("v1", _mock_item("ch1", "creativeCommon"), ts)
    assert cc["pool"] == "cc_candidate"
    assert cc["caption_provenance"] == "unverified_yt_flag"

    assert classify_video_item("v2", _mock_item("ch1", "youtube"), ts)["pool"] == "research_only"
    assert classify_video_item("v3", _mock_item("ch1", "creativeCommon", privacy="unlisted"), ts)["pool"] == "excluded"

    kids = classify_video_item("v4", _mock_item("ch1", "creativeCommon", made_for_kids=True), ts)
    assert kids["pool"] == "excluded"
    assert kids["reason"] == "made_for_kids"

    age = classify_video_item("v5", _mock_item("ch1", "creativeCommon", age_restricted=True), ts)
    assert age["pool"] == "excluded"
    assert age["reason"] == "age_restricted"

    rr = classify_video_item("v6", _mock_item("ch1", "creativeCommon", region_restricted=True), ts)
    assert rr["pool"] == "cc_candidate"
    assert rr["region_restricted"] is True

    assert classify_video_item("v7", None, ts)["pool"] == "excluded"


def test_run_audit_mocked_and_signer_cluster_disjoint_splits(tmp_path):
    ids = [f"vid_{i}" for i in range(60)]
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8")

    # Merge ch_0 and ch_1 into one shared signer cluster
    signer_map_path = tmp_path / "signer_map.json"
    signer_map = {"ch_0": "signer_shared", "ch_1": "signer_shared"}
    signer_map_path.write_text(json.dumps(signer_map), encoding="utf-8")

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
        return out

    out_dir = tmp_path / "audit_out"
    summary = run_audit(
        ids_path,
        out_dir,
        api_key="DUMMY",
        sleep_s=0.0,
        build_splits=True,
        signer_map_path=signer_map_path,
        seed=7,
        fetcher=fake_fetcher,
    )
    assert calls == [50, 10]
    assert summary["total_audited"] == 60
    assert summary["pools"]["cc_candidate"]["videos"] == 40
    assert summary["pools"]["cc_candidate"]["channels"] == 10
    assert summary["pools"]["research_only"]["videos"] == 10
    assert summary["pools"]["excluded"]["videos"] == 10
    assert summary["draft_splits"]["status"] == "draft"
    assert any("minimum 20" in w for w in summary["draft_splits"]["warnings"])
    assert len(summary["manifest_sha256"]) == 64
    assert "Draft cluster-disjoint splits" in (out_dir / "report.md").read_text(encoding="utf-8")

    rows = [json.loads(ln) for ln in (out_dir / "audit_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    cl_by_vid = {r["video_id"]: signer_map.get(r["channel_id"], r["channel_id"]) for r in rows}
    sp = {
        name: (out_dir / "splits" / f"{name}_ids.txt").read_text(encoding="utf-8").splitlines()
        for name in ("train", "val", "test")
    }
    assert sum(len(v) for v in sp.values()) == 40
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(sp[a]).isdisjoint(sp[b])
        assert {cl_by_vid[v] for v in sp[a]}.isdisjoint({cl_by_vid[v] for v in sp[b]})

    # Determinism check
    s1 = build_cluster_disjoint_splits(rows, signer_map=signer_map, seed=7)
    s2 = build_cluster_disjoint_splits(rows, signer_map=signer_map, seed=7)
    assert s1["splits"] == s2["splits"]
