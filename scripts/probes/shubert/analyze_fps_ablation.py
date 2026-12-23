"""Score the SHuBERT 24 fps vs 12 fps frame-drop ablation and check reproduction.

Usage:
  python scripts/probes/shubert/analyze_fps_ablation.py \
    --a24 D:/asl_data/samples/shubert_ablation_24fps.json \
    --a12 D:/asl_data/samples/shubert_ablation_12fps.json \
    --baseline D:/asl_data/samples/shubert_24fps_results.json \
    --out D:/asl_data/samples/shubert_fps_ablation_summary.json

Both runs are the SAME cached native-24 fps landmarks + native-24 fps RGB frames;
the 12 fps variant keeps every 2nd frame in BOTH streams (frame-drop, not a
separate re-extraction).  No shuffle/zero controls are present in the ablation
files (ctrl-every set high); the 24 fps controls remain in the original baseline.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from asl_metrics import compute_metrics  # noqa: E402

SETS = ("h2s_5val", "csk_156")


def texts(rows, key="pred"):
    return [r[key] for r in rows], [r["ref"] for r in rows]


def score(rows, key="pred"):
    hyps, refs = texts(rows, key)
    m = compute_metrics(hyps, refs)
    hyp_len = sum(len(h.split()) for h in hyps)
    ref_len = sum(len(r.split()) for r in refs)
    return {
        "n": len(rows),
        "bleu": m["bleu"], "bleu_1": m["bleu_1"], "wer": m["wer"],
        "unique": len({h.strip() for h in hyps if h.strip()}),
        "len_ratio": hyp_len / max(1, ref_len),
    }


def paired_bootstrap(rows_a, rows_b, key="pred", resamples=1000, seed=42):
    """Per-span paired bootstrap of B4(12fps) - B4(24fps) and WER delta."""
    rng = random.Random(seed)
    n = len(rows_a)
    assert n == len(rows_b) == len(rows_a)
    refs = [r["ref"] for r in rows_a]
    ha = [r[key] for r in rows_a]
    hb = [r[key] for r in rows_b]
    deltas_b4, deltas_wer = [], []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        ma = compute_metrics([ha[i] for i in idx], [refs[i] for i in idx])
        mb = compute_metrics([hb[i] for i in idx], [refs[i] for i in idx])
        deltas_b4.append(ma["bleu"] - mb["bleu"])
        deltas_wer.append(ma["wer"] - mb["wer"])
    deltas_b4.sort()
    deltas_wer.sort()
    lo = deltas_b4[int(0.025 * resamples)]
    hi = deltas_b4[int(0.975 * resamples)]
    return {
        "resamples": resamples, "seed": seed,
        "delta_bleu_mean": sum(deltas_b4) / resamples,
        "delta_bleu_ci95": [lo, hi],
        "p_delta_bleu_gt_0": sum(1 for d in deltas_b4 if d > 0) / resamples,
        "delta_wer_mean": sum(deltas_wer) / resamples,
        "delta_wer_ci95": [deltas_wer[int(0.025 * resamples)], deltas_wer[int(0.975 * resamples)]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a24", required=True)
    ap.add_argument("--a12", required=True)
    ap.add_argument("--baseline", default=None, help="original shubert_24fps_results.json (contains controls)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    a24 = json.loads(Path(args.a24).read_text(encoding="utf-8"))
    a12 = json.loads(Path(args.a12).read_text(encoding="utf-8"))
    summary = {"a24_config": a24.get("config"), "a12_config": a12.get("config"), "sets": {}}

    for key in SETS:
        r24 = a24[key]["rows"]
        r12 = a12[key]["rows"]
        assert len(r24) == len(r12), f"{key}: length mismatch {len(r24)} vs {len(r12)}"
        # Pair by identity (vid, idx) to be safe.
        m24 = {(r["vid"], r["idx"]): r for r in r24}
        m12 = {(r["vid"], r["idx"]): r for r in r12}
        assert m24.keys() == m12.keys(), key
        keys = sorted(m24)
        r24 = [m24[k] for k in keys]
        r12 = [m12[k] for k in keys]

        s24, s12 = score(r24), score(r12)
        boot = paired_bootstrap(r12, r24)  # 12 fps minus 24 fps
        entry = {"24fps": s24, "12fps": s12, "delta_12_minus_24": {
            "bleu": s12["bleu"] - s24["bleu"], "bleu_1": s12["bleu_1"] - s24["bleu_1"],
            "wer": s12["wer"] - s24["wer"]}, "paired_bootstrap": boot}
        print(f"\n=== {key} (n={len(r24)}) ===")
        for tag, s in (("24fps", s24), ("12fps", s12)):
            print(f"  {tag}: B4={s['bleu']:.2f} B1={s['bleu_1']:.2f} WER={s['wer']*100:.2f}% "
                  f"unique={s['unique']}/{s['n']} lenR={s['len_ratio']:.3f}")
        print(f"  delta(12-24): B4={entry['delta_12_minus_24']['bleu']:+.2f} "
              f"B1={entry['delta_12_minus_24']['bleu_1']:+.2f} WER={entry['delta_12_minus_24']['wer']*100:+.2f} pp")
        print(f"  paired bootstrap B4 delta: {boot['delta_bleu_mean']:+.2f} "
              f"CI [{boot['delta_bleu_ci95'][0]:+.2f}, {boot['delta_bleu_ci95'][1]:+.2f}] "
              f"p(delta>0)={boot['p_delta_bleu_gt_0']:.2f}")

        if key == "h2s_5val":
            per = {}
            for vid in sorted({r["vid"] for r in r24}):
                vr24 = [r for r in r24 if r["vid"] == vid]
                vr12 = [r for r in r12 if r["vid"] == vid]
                per[vid] = {"n": len(vr24), "24fps": score(vr24), "12fps": score(vr12)}
                print(f"    {vid}: 24fps B4={per[vid]['24fps']['bleu']:.2f} / 12fps B4={per[vid]['12fps']['bleu']:.2f}")
            entry["per_video"] = per
        summary["sets"][key] = entry

    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        check = {}
        for key in SETS:
            b = {(r["vid"], r["idx"]): r["pred"] for r in base[key]["rows"]}
            a = {(r["vid"], r["idx"]): r["pred"] for r in a24[key]["rows"]}
            same = sum(1 for k in b if b[k] == a.get(k))
            check[key] = {"n": len(b), "identical_predictions": same,
                          "match_rate": same / len(b) if b else None}
            print(f"\n[reproduction check] {key}: {same}/{len(b)} 24fps rerun predictions identical to the original run")
        summary["reproduction_vs_original_24fps"] = check

    # Show the single CSK span that motivated the fps check.
    csk12 = {r["idx"]: r for r in a12["csk_156"]["rows"]}
    csk24 = {r["idx"]: r for r in a24["csk_156"]["rows"]}
    if 2 in csk12:
        print("\n[csk#2, the earlier n=1 observation]")
        print("  12fps:", csk12[2]["pred"][:200])
        print("  24fps:", csk24[2]["pred"][:200])

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
