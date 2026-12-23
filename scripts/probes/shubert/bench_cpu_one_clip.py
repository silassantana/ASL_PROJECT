"""One-clip CPU latency / peak-RSS benchmark of the SHuBERT checkpoint-11625 stack.

Measures, inside ONE process and on the local Windows CPU (no CUDA):
  MediaPipe landmark extraction (optional; same code as extract_landmarks_cv2)
  -> hand/face crops + pose features -> 3x DINOv2 (ViT-S/14-reg, fine-tuned)
  -> ByT5-base beam-4 generation (max_length 256, as in the GPU probe).

It uses exactly one cached span (default: H2S 5-val ``bUFsn9GQsCg-8-rgb_front`` idx 12,
39 frames) and the 640x360/24 fps clip, i.e. the same input as the GPU 24 fps run.

Example (local CPU env):
  set SHUBERT_SPACE=D:\\asl_checkpoints\\shubert\\space
  set SHUBERT_FAIRSEQ_SRC=D:\\asl_checkpoints\\shubert\\fairseq_src
  set SHUBERT_MODELS_DIR=D:\\asl_checkpoints\\shubert\\models\\models
  D:\\asl_checkpoints\\shubert\\cpu_env\\Scripts\\python.exe scripts/probes/shubert/bench_cpu_one_clip.py ^
    --landmarks D:\\asl_data\\samples\\shubert_h2s24_landmarks.pkl.gz ^
    --vid bUFsn9GQsCg-8-rgb_front --idx 12 ^
    --video-dir <scratch>\\h2s_val_24fps ^
    --mp-face <...>\\face_landmarker_v2_with_blendshapes.task --mp-hand <...>\\hand_landmarker.task ^
    --threads 4 --out D:\\asl_data\\samples\\shubert_cpu_bench.json
"""
import argparse
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rss_mb(proc):
    try:
        mi = proc.memory_info()
        return {"rss_mb": mi.rss / 1048576, "peak_wset_mb": getattr(mi, "peak_wset", mi.rss) / 1048576}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--vid", default="bUFsn9GQsCg-8-rgb_front")
    ap.add_argument("--idx", type=int, default=12)
    ap.add_argument("--video-dir", required=True, help="dir with <vid>.mp4 at 640x360/24fps")
    ap.add_argument("--mp-face", default="")
    ap.add_argument("--mp-hand", default="")
    ap.add_argument("--no-mediapipe", action="store_true", help="use cached landmarks instead of re-running MediaPipe")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proc = psutil.Process()
    res = {"vid": args.vid, "idx": args.idx, "threads": args.threads,
           "beams": args.num_beams, "max_length": args.max_length,
           "device": "cpu", "torch_version": None, "timings_s": {}}
    t0 = time.perf_counter()

    import torch
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    res["torch_version"] = torch.__version__
    res["cuda_available"] = torch.cuda.is_available()

    import run_shubert_gpu as rg

    # ------ data: locate span, read the 24 fps clip, get landmarks (fresh MP or cached) ------
    with gzip.open(args.landmarks, "rb") as f:
        payload = pickle.load(f)
    face_keep = payload["face_keep"]
    matches = [v for v in payload["items"].values() if v["vid"] == args.vid and v["idx"] == args.idx]
    assert len(matches) == 1, f"found {len(matches)} matching spans"
    it = matches[0]
    res["start"], res["end"], res["n_frames_native"] = it["start"], it["end"], it["n_frames"]
    mp4 = os.path.join(args.video_dir, args.vid + ".mp4")
    cap = rg.cv2.VideoCapture(mp4)
    fps = cap.get(rg.cv2.CAP_PROP_FPS) or 24.0
    res["video_fps"] = round(fps, 3)
    frames = rg.read_clip_frames(cap, fps, it["start"], it["end"], it["n_frames"])
    cap.release()
    res["n_frames_read"] = len(frames)

    if args.no_mediapipe:
        landmarks = rg.reconstruct_landmarks(it["frames"], face_keep)
        res["landmarks"] = "cached"
    else:
        import extract_landmarks_cv2 as ex
        ex._init_worker(args.mp_face, args.mp_hand)
        item = {"key": "cpu_bench", "vid": it["vid"], "idx": it["idx"], "set": it["set"], "start": it["start"], "end": it["end"],
                "ref": it["ref"], "video": mp4}
        t = time.perf_counter()
        _, val = ex._process_clip(item)
        res["timings_s"]["mediapipe"] = time.perf_counter() - t
        res["landmark_frames"] = val["n_frames"]
        res["mp_frames_per_s"] = val["n_frames"] / max(1e-9, res["timings_s"]["mediapipe"])
        landmarks = rg.reconstruct_landmarks(val["frames"], face_keep)
        res["landmarks"] = "mediapipe_reextracted"
        if val["n_frames"] != len(frames):
            print(f"WARNING: MediaPipe frames {val['n_frames']} != video frames {len(frames)}", flush=True)
            frames = frames[:val["n_frames"]]
    res["rss_after_landmarks_mb"] = rss_mb(proc)

    # ------ models ------
    t = time.perf_counter()
    # Same hub patch as the GPU runner: load hub once, then copy SHuBERT's
    # patched attention.py / block.py into the cached hub package layers dir.
    rg.patch_dinov2_hub()
    from crop_hands import HandExtractor
    from crop_face import FaceExtractor
    from body_features import PoseProcessor
    from dinov2_features import DINOEmbedder
    from inference import SignLanguageByT5Config, SignLanguageByT5ForConditionalGeneration
    from transformers import ByT5Tokenizer

    hand_ext = HandExtractor()
    face_ext = FaceExtractor()
    pose_proc = PoseProcessor()
    mdir = rg.MODELS_DIR
    dino_face = DINOEmbedder(os.path.join(mdir, "dinov2face.pth"), batch_size=128, device=torch.device("cpu"))
    dino_hand = DINOEmbedder(os.path.join(mdir, "dinov2hand.pth"), batch_size=128, device=torch.device("cpu"))
    ckpt_dir = os.path.join(mdir, "checkpoint-11625")
    cfg = SignLanguageByT5Config.from_pretrained(ckpt_dir)
    model = SignLanguageByT5ForConditionalGeneration.from_pretrained(ckpt_dir, config=cfg).to("cpu").eval()
    tokenizer = ByT5Tokenizer.from_pretrained(os.path.join(mdir, "byt5_base"))
    res["timings_s"]["model_load"] = time.perf_counter() - t
    res["rss_after_model_load_mb"] = rss_mb(proc)

    # ------ preprocessing / features ------
    t = time.perf_counter()
    T = len(frames)
    left_frames, right_frames = hand_ext.extract_hand_frames(frames, landmarks)
    face_frames = face_ext.extract_face_frames(frames, landmarks)
    pose_emb = pose_proc.process_landmarks_sequence(landmarks)
    left_frames = rg.align_list(left_frames, T)
    right_frames = rg.align_list(right_frames, T)
    face_frames = rg.align_list(face_frames, T)
    if pose_emb.size == 0:
        pose_emb = np.full((T, 14), -9999.0, dtype=np.float32)
    elif pose_emb.shape[0] < T:
        pose_emb = np.concatenate([pose_emb, np.repeat(pose_emb[-1:], T - pose_emb.shape[0], axis=0)], axis=0)
    else:
        pose_emb = pose_emb[:T]
    pose_emb = pose_emb.astype(np.float32)
    res["timings_s"]["crops_pose"] = time.perf_counter() - t

    t = time.perf_counter()
    face_emb = dino_face.extract_embeddings_from_frames(face_frames).astype(np.float32)
    lh_emb = dino_hand.extract_embeddings_from_frames(left_frames).astype(np.float32)
    rh_emb = dino_hand.extract_embeddings_from_frames(right_frames).astype(np.float32)
    res["timings_s"]["dino_features"] = time.perf_counter() - t
    res["rss_after_features_mb"] = rss_mb(proc)

    t = time.perf_counter()
    with torch.no_grad():
        ft = torch.from_numpy(face_emb).float().unsqueeze(0)
        lt = torch.from_numpy(lh_emb).float().unsqueeze(0)
        rt = torch.from_numpy(rh_emb).float().unsqueeze(0)
        pt = torch.from_numpy(pose_emb).float().unsqueeze(0)
        ids = model.generate(face_features=ft, left_hand_features=lt, right_hand_features=rt, pose_features=pt,
                             max_length=args.max_length, num_beams=args.num_beams, early_stopping=True,
                             pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    res["timings_s"]["generate"] = time.perf_counter() - t
    res["n_new_tokens"] = int(ids.shape[1])
    res["pred"] = tokenizer.decode(ids[0], skip_special_tokens=True).strip()
    res["ref"] = it["ref"]
    res["timings_s"]["total_wall"] = time.perf_counter() - t0
    res["rss_final_mb"] = rss_mb(proc)
    res["system"] = {"cores": os.cpu_count(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", "")}
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
