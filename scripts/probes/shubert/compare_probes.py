import json, html, re, sys, os, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from asl_metrics import normalize_text, compute_metrics

ap = argparse.ArgumentParser(description="Oracle upper-bound comparison of SHuBERT, MoGloss and InternVL probes.")
ap.add_argument("--samples", default=str(Path(os.environ.get("ASL_DATA", r"D:\asl_data")) / "samples"),
                help="Directory holding shubert_24fps_results.json, csk_conf_results.json, h2s_val_conf_results.json, ivl_probe_results.json")
ARGS = ap.parse_args()
SAMPLES = Path(ARGS.samples)

def tok_f1(h, r):
    ht = normalize_text(html.unescape(h)).split()
    rt = normalize_text(r).split()
    if not ht or not rt:
        return 0.0
    from collections import Counter
    c = sum((Counter(ht) & Counter(rt)).values())
    if c == 0:
        return 0.0
    p, rec = c / len(ht), c / len(rt)
    return 2 * p * rec / (p + rec)

shub = json.loads((SAMPLES / "shubert_24fps_results.json").read_text(encoding="utf-8"))
mog_csk = json.loads((SAMPLES / "csk_conf_results.json").read_text(encoding="utf-8"))
mog_h2s = json.loads((SAMPLES / "h2s_val_conf_results.json").read_text(encoding="utf-8"))
ivl = json.loads((SAMPLES / "ivl_probe_results.json").read_text(encoding="utf-8"))

print("=== CSK 156: SHuBERT vs MoGloss complementarity ===")
m_rows = mog_csk.get("rows") or mog_csk.get("predictions") or []
s_rows = shub["csk_156"]["rows"]
i_rows = ivl.get("csk_156_rows") or []
print(f"lens: shub={len(s_rows)}, mog={len(m_rows)}, ivl={len(i_rows)}")

if len(m_rows) == len(s_rows):
    m_f1s, s_f1s, o_f1s = [], [], []
    shub_wins = mog_wins = ties = 0
    oracle_preds = []
    refs = []
    for sr, mr in zip(s_rows, m_rows):
        ref = sr["ref"]
        sp = html.unescape(sr["pred"])
        mp = mr.get("text") or ""
        sf, mf = tok_f1(sp, ref), tok_f1(mp, ref)
        s_f1s.append(sf); m_f1s.append(mf); o_f1s.append(max(sf, mf))
        if sf > mf + 1e-6:
            shub_wins += 1; oracle_preds.append(sp)
        elif mf > sf + 1e-6:
            mog_wins += 1; oracle_preds.append(mp)
        else:
            ties += 1; oracle_preds.append(mp)
        refs.append(ref)
    print(f"  MoGloss mean tokF1 : {np.mean(m_f1s)*100:.2f}%")
    print(f"  SHuBERT mean tokF1 : {np.mean(s_f1s)*100:.2f}%")
    print(f"  Oracle(M,S) tokF1  : {np.mean(o_f1s)*100:.2f}%  (SHuBERT wins {shub_wins}, MoGloss wins {mog_wins}, ties {ties})")
    om = compute_metrics(oracle_preds, refs)
    print(f"  Oracle(M,S) B4={om['bleu']:.2f} B1={om['bleu_1']:.2f} WER={om['wer']*100:.2f}%")
    # Show top 5 SHuBERT wins
    diffs = sorted(enumerate(zip(s_f1s, m_f1s)), key=lambda x: x[1][0]-x[1][1], reverse=True)
    print("\nTop 5 SHuBERT wins over MoGloss on CSK:")
    for idx, (sf, mf) in diffs[:5]:
        print(f"  csk#{idx} (S={sf*100:.0f}% vs M={mf*100:.0f}%) REF: {s_rows[idx]['ref'][:90]}")
        print(f"    SHUB: {html.unescape(s_rows[idx]['pred'])[:100]}")
        print(f"    MOG : {(m_rows[idx].get('text') or '')[:100]}")
    print("\nTop 3 MoGloss wins over SHuBERT on CSK:")
    for idx, (sf, mf) in diffs[-3:]:
        print(f"  csk#{idx} (S={sf*100:.0f}% vs M={mf*100:.0f}%) REF: {s_rows[idx]['ref'][:90]}")
        print(f"    SHUB: {html.unescape(s_rows[idx]['pred'])[:100]}")
        print(f"    MOG : {(m_rows[idx].get('text') or '')[:100]}")

print("\n=== CSK 156: exact quote/entity/story leak check ===")
quote_cnt = sum(1 for r in s_rows if '"""' in r["pred"])
entity_cnt = sum(1 for r in s_rows if "&gt;" in r["pred"] or "&lt;" in r["pred"] or "&#" in r["pred"])
empty_cnt = sum(1 for r in s_rows if not r["pred"].strip())
print(f"  SHuBERT CSK: quote_artifacts={quote_cnt}, html_entities={entity_cnt}, empty={empty_cnt}")
print(f"  SHuBERT H2S: mean_tokF1={np.mean([tok_f1(r['pred'], r['ref']) for r in shub['h2s_5val']['rows']])*100:.2f}%")
print(f"  SHuBERT CSK: mean_tokF1={np.mean([tok_f1(r['pred'], r['ref']) for r in s_rows])*100:.2f}%")

# Also check H2S oracle
mh_rows = mog_h2s.get("rows") or mog_h2s.get("predictions") or []
sh_rows = shub["h2s_5val"]["rows"]
if len(mh_rows) == len(sh_rows):
    mh_map = {(r.get("video",""), round(r.get("start_s",0),1)): r for r in mh_rows}
    pairs = []
    for sr in sh_rows:
        mr = mh_map.get((sr["vid"], round(sr["start"], 1)))
        if mr:
            pairs.append((sr, mr))
    if len(pairs) == len(sh_rows):
        sf = [tok_f1(a["pred"], a["ref"]) for a,_ in pairs]
        mf = [tok_f1(b.get("text") or "", a["ref"]) for a,b in pairs]
        mm = compute_metrics([b.get("text") or "" for _,b in pairs], [a["ref"] for a,_ in pairs])
        sm = compute_metrics([a["pred"] for a,_ in pairs], [a["ref"] for a,_ in pairs])
        op = [a["pred"] if sf[i] > mf[i] else (b.get("text") or "") for i,(a,b) in enumerate(pairs)]
        om = compute_metrics(op, [a["ref"] for a,_ in pairs])
        print(f"\nH2S 5-val matched ({len(pairs)}): MoGloss B4={mm['bleu']:.2f} tokF1={np.mean(mf)*100:.2f}% | SHuBERT B4={sm['bleu']:.2f} tokF1={np.mean(sf)*100:.2f}% | Oracle B4={om['bleu']:.2f} tokF1={np.mean([max(x,y) for x,y in zip(sf,mf)])*100:.2f}% (S wins {sum(1 for x,y in zip(sf,mf) if x>y+1e-6)}, M wins {sum(1 for x,y in zip(sf,mf) if y>x+1e-6)})")

# Also print exact InternVL CSK summary from ivl_probe_results.json
print("\n=== InternVL exact keys ===", list(ivl.keys()))
for k in ivl:
    if "metrics" in k or "zero" in k or "elapsed" in k:
        print(f"  {k}: {ivl[k]}")
