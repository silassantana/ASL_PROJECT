import os
import sys
import json
import html
import time
import re
import gzip
import pickle
import shutil
import argparse
import numpy as np
import torch
import cv2

SHUBERT_SPACE = os.environ.get("SHUBERT_SPACE", "/content/shubert_space")
FAIRSEQ_SRC = os.environ.get("SHUBERT_FAIRSEQ_SRC", "/content/fairseq_src")
MODELS_DIR = os.environ.get("SHUBERT_MODELS_DIR", "/content/shubert_models/models")

if os.path.isdir(FAIRSEQ_SRC):
    sys.path.insert(0, FAIRSEQ_SRC)
sys.path.insert(0, SHUBERT_SPACE)


def patch_dinov2_hub():
    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    hub_layers = os.path.join(torch_home, "hub", "facebookresearch_dinov2_main", "dinov2", "layers")
    if not os.path.isdir(hub_layers):
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=False)
    for fn in ("attention.py", "block.py"):
        src = os.path.join(SHUBERT_SPACE, fn)
        dst = os.path.join(hub_layers, fn)
        if os.path.isfile(src):
            shutil.copy2(src, dst)


def reconstruct_landmarks(frames_compact, face_keep):
    """Rebuild exact dict format expected by unmodified SHuBERT crop_face/crop_hands/body_features."""
    out = {}
    for i, (f_arr, h_arr, p_arr) in enumerate(frames_compact):
        d = {}
        if f_arr is not None:
            face = [[0.0, 0.0, 0.0]] * 468
            for j, fi in enumerate(face_keep):
                face[fi] = f_arr[j].astype(np.float32).tolist()
            d["face_landmarks"] = [face]
        else:
            d["face_landmarks"] = None

        if h_arr is not None:
            d["hand_landmarks"] = h_arr.astype(np.float32).tolist()
        else:
            d["hand_landmarks"] = None

        if p_arr is not None:
            pose = [[0.0, 0.0, 0.0]] * 33
            pl = p_arr.astype(np.float32).tolist()
            for j in range(len(pl)):
                pose[j] = pl[j]
            d["pose_landmarks"] = [pose]
        else:
            d["pose_landmarks"] = None

        out[i] = d
    return out


def align_list(flist, T):
    if len(flist) == 0:
        return [np.zeros((224, 224, 3), dtype=np.uint8)] * T
    if len(flist) < T:
        flist = list(flist) + [flist[-1]] * (T - len(flist))
    return flist[:T]


def read_clip_frames(cap, fps, start_s, end_s, expected_n):
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(start_s * fps)))
    end_f = min(n_total, int(round(end_s * fps)))
    frames = []
    if end_f > start_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        idx = start_f
        while idx < end_f:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
    if len(frames) < expected_n and frames:
        frames.extend([frames[-1]] * (expected_n - len(frames)))
    return frames[:expected_n]


def generate_one(model, tokenizer, device, face_emb, lh_emb, rh_emb, pose_emb, max_length=256, num_beams=4):
    with torch.no_grad():
        ft = torch.from_numpy(face_emb).float().unsqueeze(0).to(device)
        lt = torch.from_numpy(lh_emb).float().unsqueeze(0).to(device)
        rt = torch.from_numpy(rh_emb).float().unsqueeze(0).to(device)
        pt = torch.from_numpy(pose_emb).float().unsqueeze(0).to(device)
        ids = model.generate(
            face_features=ft,
            left_hand_features=lt,
            right_hand_features=rt,
            pose_features=pt,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True).strip()


def quick_bleu(hyps, refs, max_n=4):
    from collections import Counter
    def tok(s):
        return re.sub(r"[^a-z0-9' ]+", " ", html.unescape(s).lower()).split()
    num, den = [0] * max_n, [0] * max_n
    hl = rl = 0
    for h, r in zip(hyps, refs):
        ht, rt = tok(h), tok(r)
        hl += len(ht)
        rl += len(rt)
        for n in range(1, max_n + 1):
            hc = Counter(tuple(ht[i:i+n]) for i in range(max(0, len(ht)-n+1)))
            rc = Counter(tuple(rt[i:i+n]) for i in range(max(0, len(rt)-n+1)))
            num[n-1] += sum(min(c, rc[g]) for g, c in hc.items())
            den[n-1] += sum(hc.values())
    if hl == 0:
        return 0.0
    bp = 1.0 if hl > rl else float(np.exp(1.0 - rl / max(1, hl)))
    lp = 0.0
    for n in range(max_n):
        if den[n] == 0 or num[n] == 0:
            return 0.0
        lp += np.log(num[n] / den[n]) / max_n
    return round(float(100.0 * bp * np.exp(lp)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", default="/content/shubert_landmarks_24fps.pkl.gz")
    ap.add_argument("--h2s-dir", default="/content/probe_data/h2s_val_24fps")
    ap.add_argument("--csk-mp4", default="/content/probe_data/csk_walkthrough.mp4")
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--ctrl-every", type=int, default=4)
    ap.add_argument("--out", default="/content/shubert_24fps_results.json")
    ap.add_argument("--stride", type=int, default=1,
                    help="Keep every Nth cached landmark/RGB frame (1 = native 24 fps, 2 = 12 fps frame-drop ablation).")
    args = ap.parse_args()
    assert args.stride >= 1

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch_dinov2_hub()

    from crop_hands import HandExtractor
    from crop_face import FaceExtractor
    from body_features import PoseProcessor
    from dinov2_features import DINOEmbedder
    from inference import SignLanguageByT5Config, SignLanguageByT5ForConditionalGeneration
    from transformers import ByT5Tokenizer

    mdir = MODELS_DIR
    print(f"Loading cached landmarks from {args.landmarks}...", flush=True)
    face_keep = None
    all_items = {}
    for lp in [x.strip() for x in args.landmarks.split(",") if x.strip()]:
        with gzip.open(lp, "rb") as f:
            payload = pickle.load(f)
        face_keep = payload["face_keep"]
        all_items.update(payload["items"])

    h2s_items = sorted([v for v in all_items.values() if v["set"] == "h2s_5val"], key=lambda x: (x["vid"], x["idx"]))
    csk_items = sorted([v for v in all_items.values() if v["set"] == "csk_156"], key=lambda x: x["idx"])
    print(f"Loaded {len(h2s_items)} H2S + {len(csk_items)} CSK cached clips in {time.time()-t0:.1f}s", flush=True)

    hand_ext = HandExtractor()
    face_ext = FaceExtractor()
    pose_proc = PoseProcessor()
    dino_face = DINOEmbedder(f"{mdir}/dinov2face.pth", batch_size=128, device=device)
    dino_hand = DINOEmbedder(f"{mdir}/dinov2hand.pth", batch_size=128, device=device)
    ckpt_dir = f"{mdir}/checkpoint-11625"
    cfg = SignLanguageByT5Config.from_pretrained(ckpt_dir)
    model = SignLanguageByT5ForConditionalGeneration.from_pretrained(ckpt_dir, config=cfg).to(device).eval()
    tokenizer = ByT5Tokenizer.from_pretrained(f"{mdir}/byt5_base")
    print(f"All GPU models loaded in {time.time()-t0:.1f}s on {device}", flush=True)

    caps = {}
    def get_cap(path):
        if path not in caps:
            c = cv2.VideoCapture(path)
            caps[path] = (c, c.get(cv2.CAP_PROP_FPS) or 24.0)
        return caps[path]

    result = {
        "model": "ShesterG/SHuBERT checkpoint-11625",
        "config": {
            "h2s_fps": "native (24.0)",
            "csk_fps": "native (23.976)",
            "num_beams": args.num_beams,
            "max_length": args.max_length,
            "ctrl_every": args.ctrl_every,
            "stride": args.stride,
            "frame_selection": "every Nth cached 24 fps frame; RGB and landmarks dropped in step" if args.stride > 1 else "all frames",
            "max_faces": 1,
            "max_hands": 2,
            "landmarks_cached_locally": True,
        },
        "h2s_5val": None,
        "csk_156": None,
    }

    def save_now():
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        os.replace(tmp, args.out)

    def run_set(name, key, items):
        ts = time.time()
        rows = []
        for k, it in enumerate(items):
            mp4 = args.csk_mp4 if it["set"] == "csk_156" else os.path.join(args.h2s_dir, it["vid"] + ".mp4")
            cap, fps = get_cap(mp4)
            T_full = it["n_frames"]
            if T_full == 0:
                rows.append({"vid": it["vid"], "idx": it["idx"], "start": it["start"], "end": it["end"],
                             "n_frames": 0, "native_fps": round(fps, 3), "ref": it["ref"],
                             "pred": "", "pred_shuffle": None, "pred_zero": None})
                continue
            # The cached landmarks were extracted at native ~24 fps.  For the fps
            # ablation we drop every Nth frame from BOTH the RGB clip and the
            # cached landmark sequence, so the two streams stay aligned.
            all_frames = read_clip_frames(cap, fps, it["start"], it["end"], T_full)
            frames = all_frames[::args.stride]
            T = len(frames)
            if T == 0:
                rows.append({"vid": it["vid"], "idx": it["idx"], "start": it["start"], "end": it["end"],
                             "n_frames": 0, "native_fps": round(fps, 3), "ref": it["ref"],
                             "pred": "", "pred_shuffle": None, "pred_zero": None})
                continue
            landmarks_full = reconstruct_landmarks(it["frames"], face_keep)
            if args.stride == 1:
                landmarks = landmarks_full
            else:
                landmarks = {i: landmarks_full[i * args.stride] for i in range(T)}
            left_frames, right_frames = hand_ext.extract_hand_frames(frames, landmarks)
            face_frames = face_ext.extract_face_frames(frames, landmarks)
            pose_emb = pose_proc.process_landmarks_sequence(landmarks)
            left_frames = align_list(left_frames, T)
            right_frames = align_list(right_frames, T)
            face_frames = align_list(face_frames, T)
            if pose_emb.size == 0:
                pose_emb = np.full((T, 14), -9999.0, dtype=np.float32)
            elif pose_emb.shape[0] < T:
                pose_emb = np.concatenate([pose_emb, np.repeat(pose_emb[-1:], T - pose_emb.shape[0], axis=0)], axis=0)
            else:
                pose_emb = pose_emb[:T]
            pose_emb = pose_emb.astype(np.float32)

            face_emb = dino_face.extract_embeddings_from_frames(face_frames).astype(np.float32)
            lh_emb = dino_hand.extract_embeddings_from_frames(left_frames).astype(np.float32)
            rh_emb = dino_hand.extract_embeddings_from_frames(right_frames).astype(np.float32)

            pred = generate_one(model, tokenizer, device, face_emb, lh_emb, rh_emb, pose_emb,
                                max_length=args.max_length, num_beams=args.num_beams)
            pred_shuf = None
            pred_zero = None
            if k % args.ctrl_every == 0:
                rng = np.random.RandomState(42 + it["idx"])
                perm = rng.permutation(T)
                pred_shuf = generate_one(model, tokenizer, device,
                                         face_emb[perm], lh_emb[perm], rh_emb[perm], pose_emb[perm],
                                         max_length=160, num_beams=args.num_beams)
                zf = np.zeros_like(face_emb)
                zp = np.zeros_like(pose_emb)
                pred_zero = generate_one(model, tokenizer, device, zf, zf, zf, zp,
                                         max_length=160, num_beams=args.num_beams)

            rows.append({
                "vid": it["vid"], "idx": it["idx"],
                "start": it["start"], "end": it["end"],
                "n_frames": T, "native_fps": round(fps, 3), "effective_fps": round(fps / args.stride, 3),
                "ref": it["ref"],
                "pred": pred,
                "pred_shuffle": pred_shuf,
                "pred_zero": pred_zero,
            })

            if (k + 1) % 10 == 0 or (k + 1) == len(items):
                hyps = [r["pred"] for r in rows]
                refs = [r["ref"] for r in rows]
                sp = [(r["pred_shuffle"], r["ref"]) for r in rows if r.get("pred_shuffle") is not None]
                zp = [(r["pred_zero"], r["ref"]) for r in rows if r.get("pred_zero") is not None]
                b4 = quick_bleu(hyps, refs, 4)
                b1 = quick_bleu(hyps, refs, 1)
                sb4 = quick_bleu([x[0] for x in sp], [x[1] for x in sp], 4) if sp else 0.0
                zb4 = quick_bleu([x[0] for x in zp], [x[1] for x in zp], 4) if zp else 0.0
                result[key] = {
                    "quick_metrics": {"n": len(rows), "b1": b1, "b4": b4,
                                      "shuffle_b4": sb4, "zero_b4": zb4, "ctrl_n": len(sp)},
                    "elapsed_s": round(time.time() - ts, 1),
                    "rows": rows,
                }
                save_now()
                rate = (k + 1) / max(1e-6, time.time() - ts)
                eta = (len(items) - k - 1) / max(1e-6, rate)
                print(
                    f"[{name}] {k+1}/{len(items)} ({time.time()-ts:.0f}s, ETA {eta:.0f}s) "
                    f"B4={b4:.2f} B1={b1:.2f} shuf={sb4:.2f} zero={zb4:.2f} | "
                    f"REF: {it['ref'][:48]} | PRED: {pred[:68]}",
                    flush=True,
                )

    run_set("H2S_24", "h2s_5val", h2s_items)
    run_set("CSK_24", "csk_156", csk_items)
    for c, _ in caps.values():
        c.release()
    save_now()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
