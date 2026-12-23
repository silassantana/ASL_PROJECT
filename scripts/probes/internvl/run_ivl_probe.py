import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode


def sh(cmd, cwd=None):
    print(f"\n>>> {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=224):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def sample_clip_frames(cap, start_s: float, end_s: float, fps: float, *, max_frames: int = 32, target_fps: float = 8.0, transform=None, zero: bool = False):
    dur = max(0.2, end_s - start_s)
    n_want = max(8, min(max_frames, int(round(dur * target_fps))))
    times = np.linspace(start_s, max(start_s, end_s - 0.05), n_want)
    imgs = []
    for t in times:
        if zero:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, frame = cap.read()
            if not ok:
                img = Image.new("RGB", (224, 224), (0, 0, 0))
            else:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgs.append(transform(img))
    pixel_values = torch.stack(imgs, dim=0)  # (N, 3, 224, 224)
    num_patches_list = [1] * len(imgs)
    return pixel_values, num_patches_list


def make_prompt(n_frames: int, instruction: str) -> str:
    prefix = "".join(f"Frame{i+1}: <image>\n" for i in range(n_frames))
    return f"{prefix}{instruction}"


def main():
    t_all = time.monotonic()
    repo = Path("/content/ASL_PROJECT")
    if repo.exists():
        sh("git pull --ff-only origin main", cwd=repo)
    else:
        sh("git clone --depth 1 https://github.com/silassantana/ASL_PROJECT.git /content/ASL_PROJECT")
    sh("pip install -q sacrebleu jiwer huggingface_hub sentencepiece einops timm gdown 'protobuf>=7' 'transformers==4.46.3'")

    # Download data from Drive (temp links will be revoked once DOWNLOADS_COMPLETE prints)
    data_dir = Path("/content/probe_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    h2s_tar = data_dir / "h2s_val_bundle.tar"
    csk_mp4 = data_dir / "csk_walkthrough.mp4"
    csk_vtt = data_dir / "csk.en.vtt"
    if not h2s_tar.is_file() or h2s_tar.stat().st_size < 40_000_000:
        sh(f"gdown --id 1-e9eLBrhf1HZo7rF7RBZxLZ12EU9jxaO -O {h2s_tar}")
    if not csk_mp4.is_file() or csk_mp4.stat().st_size < 60_000_000:
        sh(f"gdown --id 1rcb1aeuk9QGbYRgSS492fAHQKbfNqPrn -O {csk_mp4}")
    if not csk_vtt.is_file():
        sh(f"gdown --id 19mcb7fbNANaZAHoZFaBdX89qGj5KvCjx -O {csk_vtt}")
    h2s_dir = data_dir / "h2s_val"
    h2s_dir.mkdir(exist_ok=True)
    sh(f"tar -xf {h2s_tar} -C {h2s_dir}")
    print("DOWNLOADS_COMPLETE", flush=True)

    sys.path.insert(0, str(repo))
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    from asl_metrics import compute_metrics, normalize_text
    from scripts.eval_video_vs_subtitles import _token_f1_overlap, parse_subtitles

    # Download checkpoint-4937 only
    ckpt_root = Path("/content/ivl_ckpt")
    print("Downloading PhoenixHu/finetune_internvl2_5_how2sign_openasl_2b_1224 checkpoint-4937...", flush=True)
    snapshot_download(
        "PhoenixHu/finetune_internvl2_5_how2sign_openasl_2b_1224",
        allow_patterns=["checkpoint-4937/*"],
        ignore_patterns=["checkpoint-4937/rng_state_*", "checkpoint-4937/training_args.bin", "checkpoint-4937/global_step*"],
        local_dir=str(ckpt_root),
    )
    ckpt_dir = ckpt_root / "checkpoint-4937"
    # Fix config so flash_attention_2 is disabled on T4
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(cfg.get("llm_config"), dict):
        cfg["llm_config"]["attn_implementation"] = "eager"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print("Building InternVL2.5-2B (image_size=224) and merging checkpoint-4937 LoRA (scaling=2.0)...", flush=True)
    from safetensors.torch import load_file
    from transformers import AutoConfig

    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True, use_fast=False)
    ivl_cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    ivl_cfg.force_image_size = 224
    if hasattr(ivl_cfg, "vision_config"):
        ivl_cfg.vision_config.image_size = 224
    if hasattr(ivl_cfg, "llm_config"):
        ivl_cfg.llm_config.attn_implementation = "eager"
    model = AutoModel.from_config(ivl_cfg, trust_remote_code=True).to(torch.float16)
    model.num_image_token = int((224 // ivl_cfg.vision_config.patch_size) ** 2 * (ivl_cfg.downsample_ratio ** 2))
    print(f"Configured model num_image_token={model.num_image_token}", flush=True)
    raw_sd = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
    merged_sd = {}
    lora_a = {}
    lora_b = {}
    for k, v in raw_sd.items():
        if ".lora_A.default.weight" in k:
            lora_a[k.replace("language_model.base_model.model.", "language_model.").replace(".lora_A.default.weight", ".weight")] = v
        elif ".lora_B.default.weight" in k:
            lora_b[k.replace("language_model.base_model.model.", "language_model.").replace(".lora_B.default.weight", ".weight")] = v
        else:
            nk = k.replace("language_model.base_model.model.", "language_model.").replace(".base_layer.weight", ".weight")
            merged_sd[nk] = v
    scaling = 2.0  # InternVL wrap_llm_lora default: lora_alpha = 2 * r
    assert set(lora_a) == set(lora_b) and len(lora_a) > 0
    for nk, a in lora_a.items():
        b = lora_b[nk]
        delta = (b.float() @ a.float()) * scaling
        merged_sd[nk] = (merged_sd[nk].float() + delta).to(torch.float16)
    del raw_sd, lora_a, lora_b
    missing, unexpected = model.load_state_dict(merged_sd, strict=False)
    print(f"MERGED LoRA ({len(merged_sd)} keys): missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing or unexpected:
        print("  missing sample:", missing[:5], "unexpected sample:", unexpected[:5], flush=True)
        raise RuntimeError("Checkpoint merge mismatch!")
    del merged_sd
    model = model.eval().cuda()
    print("MODEL_LOADED_OK", flush=True)

    transform = build_transform(224)
    gen_cfg = dict(max_new_tokens=64, do_sample=False)

    # Quick prompt probe on first 2 clips of DwlVtUKfv3s
    prompt_candidates = [
        "Translate this sign language video into English.",
        "Please translate the sign language video to English.",
        "What is the English translation of this American Sign Language video?",
    ]
    v0 = h2s_dir / "DwlVtUKfv3s-5-rgb_front.mp4"
    c0 = parse_subtitles(h2s_dir / "DwlVtUKfv3s-5-rgb_front.srt")
    cap0 = cv2.VideoCapture(str(v0))
    fps0 = cap0.get(cv2.CAP_PROP_FPS) or 12.0
    print("\n=== PROMPT PROBE (DwlVtUKfv3s clip 0) ===", flush=True)
    pv0, np0 = sample_clip_frames(cap0, c0[0]["start_s"], c0[0]["end_s"], fps0, max_frames=32, transform=transform)
    pv0 = pv0.to(dtype=torch.float16, device="cuda")
    print("REF:", c0[0]["text"], flush=True)
    for pr in prompt_candidates:
        out = model.chat(tok, pv0, make_prompt(len(np0), pr), gen_cfg, num_patches_list=np0, history=None, return_history=False)
        print(f"  [{pr[:40]}] -> {out}", flush=True)
    cap0.release()

    # Use canonical instruction
    instruction = "Translate this sign language video into English."

    # 1. H2S 5-val (63 spans) + zero control on first 15 spans
    h2s_vids = sorted(h2s_dir.glob("*.mp4"))
    h2s_rows = []
    t0 = time.monotonic()
    for vp in h2s_vids:
        srt = h2s_dir / f"{vp.stem}.srt"
        cues = parse_subtitles(srt)
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        for ci, c in enumerate(cues):
            pv, npl = sample_clip_frames(cap, c["start_s"], c["end_s"], fps, max_frames=32, transform=transform)
            pv = pv.to(dtype=torch.float16, device="cuda")
            pred = model.chat(tok, pv, make_prompt(len(npl), instruction), gen_cfg, num_patches_list=npl, history=None, return_history=False).strip()
            h2s_rows.append({"video": vp.stem, "start_s": c["start_s"], "end_s": c["end_s"], "reference": c["text"], "prediction": pred})
        cap.release()
        print(f"  H2S {vp.stem}: {len(cues)} clips done ({time.monotonic()-t0:.1f}s)", flush=True)

    hm = compute_metrics([r["prediction"] for r in h2s_rows], [r["reference"] for r in h2s_rows])
    h_uniq = len({normalize_text(r["prediction"]) for r in h2s_rows})
    print(f"\nH2S_5VAL IVL-2B: n={len(h2s_rows)} B4={hm['bleu']:.2f} B1={hm['bleu_1']:.2f} WER={hm['wer']*100:.2f}% uniq={h_uniq}/{len(h2s_rows)} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Zero control on 15 H2S spans
    z_preds = []
    for r in h2s_rows[:15]:
        pv, npl = sample_clip_frames(None, 0.0, 4.0, 12.0, max_frames=16, transform=transform, zero=True)
        pv = pv.to(dtype=torch.float16, device="cuda")
        z_preds.append(model.chat(tok, pv, make_prompt(len(npl), instruction), gen_cfg, num_patches_list=npl, history=None, return_history=False).strip())
    zm = compute_metrics(z_preds, [r["reference"] for r in h2s_rows[:15]])
    print(f"H2S_ZERO_15 IVL-2B: B4={zm['bleu']:.2f} uniq={len({normalize_text(x) for x in z_preds})}/15 sample={z_preds[0]!r}", flush=True)

    # 2. CSK 156 oracle_025 spans
    csk_spans = json.loads(Path("/content/csk_156_spans.json").read_text(encoding="utf-8"))
    cap_csk = cv2.VideoCapture(str(csk_mp4))
    fps_csk = cap_csk.get(cv2.CAP_PROP_FPS) or 23.976
    csk_rows = []
    t1 = time.monotonic()
    for i, sp in enumerate(csk_spans, 1):
        pv, npl = sample_clip_frames(cap_csk, sp["start_s"], sp["end_s"], fps_csk, max_frames=32, transform=transform)
        pv = pv.to(dtype=torch.float16, device="cuda")
        pred = model.chat(tok, pv, make_prompt(len(npl), instruction), gen_cfg, num_patches_list=npl, history=None, return_history=False).strip()
        csk_rows.append({"start_s": sp["start_s"], "end_s": sp["end_s"], "reference": sp["reference"], "prediction": pred, "token_f1": round(_token_f1_overlap(pred, sp["reference"]), 4)})
        if i % 30 == 0 or i == len(csk_spans):
            print(f"  CSK {i}/{len(csk_spans)} ({time.monotonic()-t1:.1f}s)", flush=True)
    cap_csk.release()

    cm = compute_metrics([r["prediction"] for r in csk_rows], [r["reference"] for r in csk_rows])
    csm = compute_metrics([" ".join(r["prediction"] for r in csk_rows)], [" ".join(r["reference"] for r in csk_rows)])
    c_uniq = len({normalize_text(r["prediction"]) for r in csk_rows})
    c_f1 = float(np.mean([r["token_f1"] for r in csk_rows]))
    print(f"\nCSK_156 IVL-2B: n={len(csk_rows)} B4={cm['bleu']:.2f} B1={cm['bleu_1']:.2f} WER={cm['wer']*100:.2f}% TokF1={c_f1*100:.1f}% uniq={c_uniq}/156 | stream B4={csm['bleu']:.2f} WER={csm['wer']*100:.2f}% ({time.monotonic()-t1:.1f}s)", flush=True)

    # Save top 5 CSK samples
    for r in sorted(csk_rows, key=lambda x: x["token_f1"], reverse=True)[:3]:
        print(f"  TOP F1={r['token_f1']:.2f} REF={r['reference'][:55]!r} | PRED={r['prediction'][:85]!r}", flush=True)

    out = {
        "model": "PhoenixHu/finetune_internvl2_5_how2sign_openasl_2b_1224 (checkpoint-4937)",
        "instruction": instruction,
        "max_frames": 32,
        "h2s_5val_metrics": {**hm, "unique": h_uniq},
        "h2s_5val_rows": h2s_rows,
        "h2s_zero_15": {**zm, "samples": z_preds[:3]},
        "csk_156_metrics": {**cm, "mean_token_f1": c_f1, "unique": c_uniq, "stream": csm},
        "csk_156_rows": csk_rows,
        "elapsed_s": round(time.monotonic() - t_all, 1),
    }
    Path("/content/ivl_probe_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL DONE in {time.monotonic()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
