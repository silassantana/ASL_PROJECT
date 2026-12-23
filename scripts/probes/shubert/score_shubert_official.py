import sys, json, html, re, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from asl_metrics import compute_metrics, ensure_metrics_available, normalize_text
from eval_video_vs_subtitles import _stream_metrics

def score_shubert_json(path: str):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ensure_metrics_available()
    print(f"=== {d.get('model')} | {d.get('config')} ===")
    for key in ("h2s_5val", "csk_156"):
        sec = d.get(key)
        if not sec:
            continue
        rows = sec["rows"]
        print(f"\n--- {key} (n={len(rows)}, elapsed={sec.get('elapsed_s')}s) ---")
        for variant, field in [("raw", "pred"), ("html_unescaped", "pred")]:
            hyps = [html.unescape(r[field]) if variant == "html_unescaped" else r[field] for r in rows]
            refs = [r["ref"] for r in rows]
            m = compute_metrics(hyps, refs)
            # per-video stream metrics
            by_vid = {}
            for r, h in zip(rows, hyps):
                by_vid.setdefault(r["vid"], []).append((r["start"], r["end"], r["ref"], h))
            # compute per-video then corpus stream
            all_pred_segs, all_ref_segs = [], []
            for vid in sorted(by_vid):
                items = sorted(by_vid[vid], key=lambda x: x[0])
                p_txt = " ".join(x[3] for x in items if x[3].strip())
                r_txt = " ".join(x[2] for x in items if x[2].strip())
                all_pred_segs.append(p_txt)
                all_ref_segs.append(r_txt)
            sm = compute_metrics(all_pred_segs, all_ref_segs)
            uniq = len(set(h.strip() for h in hyps if h.strip()))
            print(f"  [{variant}] B4={m['bleu']:.2f} B1={m['bleu_1']:.2f} WER={m['wer']*100:.2f}% uniq={uniq}/{len(rows)} | stream B4={sm['bleu']:.2f} WER={sm['wer']*100:.2f}%")
        for ctrl, field in [("shuffle", "pred_shuffle"), ("zero", "pred_zero")]:
            pairs = [(html.unescape(r[field]), r["ref"]) for r in rows if r.get(field) is not None]
            if pairs:
                cm = compute_metrics([p[0] for p in pairs], [p[1] for p in pairs])
                cuniq = len(set(p[0].strip() for p in pairs if p[0].strip()))
                print(f"  [{ctrl}] n={len(pairs)} B4={cm['bleu']:.2f} B1={cm['bleu_1']:.2f} WER={cm['wer']*100:.2f}% uniq={cuniq}/{len(pairs)}")
        if key == "h2s_5val":
            print("  Per-video H2S:")
            by_vid = {}
            for r in rows:
                by_vid.setdefault(r["vid"], []).append(r)
            for vid in sorted(by_vid):
                vr = by_vid[vid]
                vm = compute_metrics([html.unescape(x["pred"]) for x in vr], [x["ref"] for x in vr])
                print(f"    {vid}: n={len(vr)} B4={vm['bleu']:.2f} B1={vm['bleu_1']:.2f} WER={vm['wer']*100:.2f}%")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="SHuBERT probe results JSON (e.g. D:/asl_data/samples/shubert_24fps_results.json)")
    score_shubert_json(ap.parse_args().path)
