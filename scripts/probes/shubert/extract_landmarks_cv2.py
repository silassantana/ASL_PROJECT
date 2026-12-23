import os
import re
import sys
import json
import time
import pickle
import gzip
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

FACE_KEEP = sorted({0, 18, 54, 69, 118, 156, 164, 168, 212, 299, 301, 336, 347, 432})


def parse_srt_ts(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    h, m, s = ts.split(":")
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


def parse_srt(path: str):
    with open(path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    spans = []
    for b in re.split(r"\r?\n\r?\n+", text.strip()):
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ti = 1 if ("-->" not in lines[0] and len(lines) >= 3 and "-->" in lines[1]) else 0
        if "-->" not in lines[ti]:
            continue
        a, c = lines[ti].split("-->")
        ref = " ".join(lines[ti + 1 :]).strip()
        if ref:
            spans.append({"start": parse_srt_ts(a), "end": parse_srt_ts(c.split()[0]), "ref": ref})
    return spans


# Per-worker initialized detectors
_DET = {}


def _init_worker(mp_face_path, mp_hand_path):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    os.environ["GLOG_minloglevel"] = "3"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    base_f = python.BaseOptions(model_asset_path=mp_face_path)
    _DET["face"] = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=base_f,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
    )
    base_h = python.BaseOptions(model_asset_path=mp_hand_path)
    _DET["hand"] = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_h,
            num_hands=2,
            min_hand_detection_confidence=0.05,
        )
    )
    _DET["holistic"] = mp.solutions.holistic.Holistic(min_detection_confidence=0.1)


def _process_clip(item):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(item["video"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(item["start"] * fps)))
    end_f = min(n_total, int(round(item["end"] * fps)))

    face_det = _DET["face"]
    hand_det = _DET["hand"]
    hol = _DET["holistic"]

    out_frames = []
    if end_f > start_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        idx = start_f
        while idx < end_f:
            ret, bgr = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = hol.process(rgb)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            fp = face_det.detect(mp_img)
            hp = hand_det.detect(mp_img)

            f_arr = None
            if fp.face_landmarks:
                fl = fp.face_landmarks[0]
                f_arr = np.array([[fl[i].x, fl[i].y, fl[i].z] for i in FACE_KEEP], dtype=np.float16)

            h_arr = None
            if hp.hand_landmarks:
                h_arr = np.array(
                    [[[lm.x, lm.y, lm.z] for lm in h] for h in hp.hand_landmarks],
                    dtype=np.float16,
                )

            p_arr = None
            if res.pose_landmarks:
                pl = res.pose_landmarks.landmark
                p_arr = np.array([[pl[i].x, pl[i].y, pl[i].z] for i in range(25)], dtype=np.float16)

            out_frames.append((f_arr, h_arr, p_arr))
            idx += 1
    cap.release()
    return item["key"], {
        "vid": item["vid"],
        "idx": item["idx"],
        "set": item["set"],
        "start": item["start"],
        "end": item["end"],
        "ref": item["ref"],
        "fps": float(fps),
        "n_frames": len(out_frames),
        "frames": out_frames,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract MediaPipe face/hand/pose landmarks for the SHuBERT probe (24 fps clips).")
    ap.add_argument("--mp-face", default=os.environ.get("SHUBERT_MP_FACE", "mp_tasks/face_landmarker_v2_with_blendshapes.task"))
    ap.add_argument("--mp-hand", default=os.environ.get("SHUBERT_MP_HAND", "mp_tasks/hand_landmarker.task"))
    ap.add_argument("--h2s-dir", default=os.environ.get("SHUBERT_H2S24_DIR", ""), help="dir with the five 24 fps H2S val mp4s")
    ap.add_argument("--h2s-srt-dir", default=os.environ.get("SHUBERT_H2S_SRT_DIR", ""), help="dir with the five .srt files")
    ap.add_argument("--csk-mp4", default=os.environ.get("SHUBERT_CSK_MP4", ""))
    ap.add_argument("--csk-spans", default=os.environ.get("SHUBERT_CSK_SPANS", ""))
    ap.add_argument("--sets", default="h2s,csk", help="comma list: h2s,csk")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    want = {s.strip() for s in args.sets.split(",") if s.strip()}

    t0 = time.time()
    items = []
    if "h2s" in want:
        if not args.h2s_dir or not args.h2s_srt_dir:
            raise SystemExit("--h2s-dir and --h2s-srt-dir are required for --sets h2s")
        # H2S 5-val (63 spans from five videos)
        for fn in sorted(os.listdir(args.h2s_srt_dir)):
            if fn.endswith(".srt"):
                vid = fn[:-4]
                mp4 = os.path.join(args.h2s_dir, vid + ".mp4")
                for si, sp in enumerate(parse_srt(os.path.join(args.h2s_srt_dir, fn))):
                    items.append({
                        "key": f"h2s:{vid}:{si}",
                        "set": "h2s_5val",
                        "vid": vid,
                        "idx": si,
                        "video": mp4,
                        **sp,
                    })
    if "csk" in want:
        # CSK 156 oracle spans from one 23.4 min video
        csk_raw = json.load(open(args.csk_spans, "r", encoding="utf-8"))
        for si, sp in enumerate(csk_raw):
            items.append({
                "key": f"csk:csk:{si}",
                "set": "csk_156",
                "vid": "csk",
                "idx": si,
                "video": args.csk_mp4,
                "start": float(sp["start_s"]),
                "end": float(sp["end_s"]),
                "ref": sp["reference"],
            })

    n_workers = args.workers
    print(f"Extracting MediaPipe landmarks for {len(items)} clips using {n_workers} CPU workers...", flush=True)

    results = {}
    done = 0
    total_frames = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(args.mp_face, args.mp_hand)) as ex:
        futs = [ex.submit(_process_clip, it) for it in items]
        for fut in as_completed(futs):
            k, val = fut.result()
            results[k] = val
            done += 1
            total_frames += val["n_frames"]
            if done % 15 == 0 or done == len(items):
                el = time.time() - t0
                rate = done / max(1e-6, el)
                eta = (len(items) - done) / max(1e-6, rate)
                print(
                    f"  {done}/{len(items)} clips ({total_frames} frames) in {el:.1f}s "
                    f"({total_frames/max(1e-6,el):.1f} fps agg, ETA {eta:.0f}s)",
                    flush=True,
                )

    payload = {
        "face_keep": FACE_KEEP,
        "items": results,
    }
    tmp = args.out + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, args.out)
    sz = os.path.getsize(args.out) / (1024 * 1024)
    print(f"SAVED {args.out} ({sz:.2f} MB, {total_frames} frames) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
