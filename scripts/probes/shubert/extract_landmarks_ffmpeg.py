import os
import re
import json
import time
import pickle
import gzip
import subprocess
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


def _read_frames_ffmpeg(video_path: str, start_s: float, end_s: float, w: int = 640, h: int = 360):
    dur = max(0.05, end_s - start_s)
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start_s:.4f}",
        "-i", video_path,
        "-t", f"{dur:.4f}",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return []
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w, 3)
    return arr


def _process_clip(item):
    import mediapipe as mp
    frames = _read_frames_ffmpeg(item["video"], item["start"], item["end"], 640, 360)
    face_det = _DET["face"]
    hand_det = _DET["hand"]
    hol = _DET["holistic"]

    out_frames = []
    for i in range(len(frames)):
        rgb = np.ascontiguousarray(frames[i])
        res = hol.process(rgb)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        fp = face_det.detect(mp_img)
        hp = hand_det.detect(mp_img)

        f_arr = None
        if fp.face_landmarks:
            fl = fp.face_landmarks[0]
            f_arr = np.array([[fl[j].x, fl[j].y, fl[j].z] for j in FACE_KEEP], dtype=np.float16)

        h_arr = None
        if hp.hand_landmarks:
            h_arr = np.array(
                [[[lm.x, lm.y, lm.z] for lm in h] for h in hp.hand_landmarks],
                dtype=np.float16,
            )

        p_arr = None
        if res.pose_landmarks:
            pl = res.pose_landmarks.landmark
            p_arr = np.array([[pl[j].x, pl[j].y, pl[j].z] for j in range(25)], dtype=np.float16)

        out_frames.append((f_arr, h_arr, p_arr))

    return item["key"], {
        "vid": item["vid"],
        "idx": item["idx"],
        "set": "h2s_5val",
        "start": item["start"],
        "end": item["end"],
        "ref": item["ref"],
        "fps": 24.0,
        "n_frames": len(out_frames),
        "frames": out_frames,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract MediaPipe landmarks for the 63 H2S 5-val spans on a Linux box using ffmpeg rawvideo frames.")
    ap.add_argument("--mp-face", default=os.environ.get("SHUBERT_MP_FACE", "mp_tasks/face_landmarker_v2_with_blendshapes.task"))
    ap.add_argument("--mp-hand", default=os.environ.get("SHUBERT_MP_HAND", "mp_tasks/hand_landmarker.task"))
    ap.add_argument("--h2s-dir", default=os.environ.get("SHUBERT_H2S24_DIR", "h2s_val_24fps"))
    ap.add_argument("--workers", type=int, default=min(4, max(1, os.cpu_count() or 2)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    items = []
    for fn in sorted(os.listdir(args.h2s_dir)):
        if fn.endswith(".srt"):
            vid = fn[:-4]
            mp4 = os.path.join(args.h2s_dir, vid + ".mp4")
            for si, sp in enumerate(parse_srt(os.path.join(args.h2s_dir, fn))):
                items.append({
                    "key": f"h2s:{vid}:{si}",
                    "vid": vid,
                    "idx": si,
                    "video": mp4,
                    **sp,
                })

    n_workers = args.workers
    print(f"[arch] Extracting H2S_24 MediaPipe landmarks: {len(items)} clips, {n_workers} workers", flush=True)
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
            if done % 10 == 0 or done == len(items):
                el = time.time() - t0
                eta = (len(items) - done) / max(1e-6, done / max(1e-6, el))
                print(f"  {done}/{len(items)} clips ({total_frames}f) in {el:.1f}s ({total_frames/max(1e-6,el):.1f} fps agg, ETA {eta:.0f}s)", flush=True)

    payload = {"face_keep": FACE_KEEP, "items": results}
    tmp = args.out + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, args.out)
    sz = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[arch] SAVED {args.out} ({sz:.2f} MB, {total_frames}f) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
