# SHuBERT probe + ablation scripts (2026-12-23)

Scripts that back the SHuBERT rows of `docs/MULTIMODAL_PROBES_2026-12-23.md` and the
follow-up `docs/SHUBERT_FPS_ABLATION_2026-12-23.md`.

**Read `provenance.json` first.** `checkpoint-11625` is a GSL fine-tune (step 11625) of an
unpublished YouTube-ASL translation base (`checkpoint-184000`, referenced only in
`config._name_or_path`). The HF repo is MIT-tagged but its model card is empty; upstream
weights/training-data terms were not audited. The probe is **zero-shot on How2Sign/CSK**,
not a comparison at equal training.

## Files

| file | purpose |
|---|---|
| `prepare_h2s_24fps.py` | Re-export the five H2S 5-val raw videos at 640x360 while keeping native 24 fps + copy `.srt`. |
| `extract_landmarks_cv2.py` | MediaPipe face/hand/holistic pose landmarks for 63 H2S + 156 CSK spans (OpenCV reader, runs on Windows). Works with `--sets h2s`, `--sets csk` or both. |
| `extract_landmarks_ffmpeg.py` | Same for the 63 H2S spans on Linux/arch using ffmpeg rawvideo frames. |
| `setup_colab_gpu.py` | Fresh Colab T4 setup: downloads Space code + model weights, clones fairseq v0.12.2, builds `/content/shubert_env`, verifies weight sha256. |
| `run_shubert_gpu.py` | GPU inference from the cached 24 fps landmarks + 24 fps RGB clips. `--stride 1` is the original run; `--stride 2` = the 12 fps frame-drop ablation (drops every 2nd frame from BOTH RGB and landmarks). |
| `run_fps_ablation_colab.sh` | Runs stride 2 and stride 1 (no controls) in `/content`. |
| `analyze_fps_ablation.py` | Scores 24 vs 12 fps (B4/B1/WER/unique/lenR), paired bootstrap, per-video H2S, reproduction check vs the original 24 fps JSON. |
| `score_shubert_official.py` | Official `asl_metrics` scoring (adds HTML-unescape, per-video stream, controls, unique counts). |
| `compare_probes.py` | Reference-selected oracle comparison (`max` per span by token-F1) SHuBERT vs MoGloss (and InternVL summary). **Not an executable router.** |
| `bench_cpu_one_clip.py` | One-clip local CPU latency / peak-RSS measurement (MediaPipe -> crops -> DINOv2 -> ByT5). |
| `provenance.json` | Exact repos/revisions/file sha256, environment pins, checkpoint-184000 availability check. |

InternVL probe: `scripts/probes/internvl/run_ivl_probe.py` (Colab runner; results JSON
`D:\asl_data\samples\ivl_probe_results.json`). It needs a T4+ and downloads its own
weights/data; kept for audit.

## Reproducing the original 24 fps probe (Colab T4)

From the Windows box (`colab` = `C:\Users\silas\.local\bin\colab.exe`):

```powershell
colab sessions                     # must show the shared T4 session is free / allowed
colab new -s probe_shub --gpu T4
colab upload -s probe_shub scripts\probes\shubert\setup_colab_gpu.py /content/setup_colab_gpu.py
colab exec   -s probe_shub --timeout 0 -f scripts\probes\shubert\setup_colab_gpu.py
```

Data/scripts uploaded to `/content` (make `/content/probe_data/h2s_val_24fps` first):

| local | remote |
|---|---|
| `D:\asl_data\samples\shubert_h2s24_landmarks.pkl.gz` | `/content/shubert_h2s24_landmarks.pkl.gz` |
| `D:\asl_data\samples\shubert_landmarks_24fps.pkl.gz` (CSK only) | `/content/shubert_csk24_landmarks.pkl.gz` |
| `D:\asl_data\samples\csk_walkthrough.mp4` | `/content/probe_data/csk_walkthrough.mp4` |
| `D:\asl_checkpoints\shubert\h2s_val_24fps\<vid>.mp4` (5) | `/content/probe_data/h2s_val_24fps/<vid>.mp4` |
| `scripts/probes/shubert/run_shubert_gpu.py` | `/content/run_shubert_gpu.py` |

Then in the Colab kernel (e.g. a small `.py` passed to `colab exec -s probe_shub -f`):

```python
import subprocess
cmd = ("cd /content && MPLBACKEND=Agg nohup /content/shubert_env/bin/python -u /content/run_shubert_gpu.py "
       "--landmarks /content/shubert_h2s24_landmarks.pkl.gz,/content/shubert_csk24_landmarks.pkl.gz "
       "--ctrl-every 4 --out /content/shubert_24fps_results.json > /content/shubert_24fps.log 2>&1 < /dev/null &")
subprocess.Popen(cmd, shell=True)
```

The 2026-12-23 run (beam 4, max_length 256, ctrl_every 4) took 26.5 s model load + 327.4 s
for H2S (63 rows, 16x2 controls) + 841.0 s for CSK (156 rows, 39x2 controls) on a T4.
Download `/content/shubert_24fps_results.json` to `D:\asl_data\samples\`, then:

```powershell
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\score_shubert_official.py D:\asl_data\samples\shubert_24fps_results.json
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\compare_probes.py --samples D:\asl_data\samples
colab stop -s probe_shub
colab sessions                     # verify 0 active
```

`compare_probes.py` prints the **oracle upper bound** (choosing per span with the reference).
It is a ceiling, not a router, and the CSK set is 156 spans from a single video.

## Regenerating the five 24 fps clips and the cached landmarks

The 24 fps clips are just the raw 24 fps/720p videos downscaled to 640x360 (frame count
unchanged — verified against the raw videos on 2026-12-23). `curl`-less Windows: use OpenCV.

```powershell
# 24 fps clips + copied .srt (out dir = D:\asl_checkpoints\shubert\h2s_val_24fps)
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\prepare_h2s_24fps.py `
  --raw-dir D:\how-to-sign\raw_videos --srt-dir D:\asl_data\samples\h2s_val_5 --out-dir D:\asl_checkpoints\shubert\h2s_val_24fps

# H2S, Windows (63 spans): note the srt files live in h2s_val_5, NOT videos_360p
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\extract_landmarks_cv2.py --sets h2s `
  --h2s-dir D:\asl_checkpoints\shubert\h2s_val_24fps --h2s-srt-dir D:\asl_checkpoints\shubert\h2s_val_24fps `
  --mp-face D:\asl_checkpoints\shubert\mp_tasks\face_landmarker_v2_with_blendshapes.task `
  --mp-hand D:\asl_checkpoints\shubert\mp_tasks\hand_landmarker.task `
  --out D:\asl_data\samples\shubert_h2s24_landmarks.pkl.gz

# CSK, Windows (156 spans)
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\extract_landmarks_cv2.py --sets csk `
  --csk-mp4 D:\asl_data\samples\csk_walkthrough.mp4 --csk-spans D:\asl_data\samples\csk_oracle_025_spans156.json `
  --mp-face D:\asl_checkpoints\shubert\mp_tasks\face_landmarker_v2_with_blendshapes.task `
  --mp-hand D:\asl_checkpoints\shubert\mp_tasks\hand_landmarker.task `
  --out D:\asl_data\samples\shubert_landmarks_24fps.pkl.gz

# arch: python extract_landmarks_ffmpeg.py --h2s-dir <dir with 5 mp4+.srt> --out <h2s pickle>
```

(`face_landmarker_v2_with_blendshapes.task` / `hand_landmarker.task` are also in the
ShesterG/SHuBERT HF repo under `models/`.) `extract_landmarks_cv2.py --sets h2s,csk`
can do both in one run; the archived pickles are one per set only because the CSK run was
started with the H2S srt dir unavailable.

## 12 vs 24 fps frame-drop ablation

Same cached landmarks + same 24 fps clips; `--stride 2` keeps every 2nd frame in both streams.
No shuffle/zero controls are run (the 24 fps controls already exist in the original JSON).
`run_fps_ablation_colab.sh` runs stride 2 then stride 1 so the 24 fps main predictions can be
checked for exact reproduction against the original run.

```powershell
# after setup + uploads as above, plus run_fps_ablation_colab.sh -> /content/run_fps_ablation_colab.sh
# from the Colab kernel: subprocess.Popen("cd /content && nohup bash /content/run_fps_ablation_colab.sh > /content/ablation_driver.log 2>&1 < /dev/null &", shell=True)
colab download -s shub_fps_ablation /content/shubert_ablation_12fps.json D:\asl_data\samples\shubert_ablation_12fps.json
colab download -s shub_fps_ablation /content/shubert_ablation_24fps.json D:\asl_data\samples\shubert_ablation_24fps.json
D:\Code\ASL_PROJECT\.venv\Scripts\python.exe scripts\probes\shubert\analyze_fps_ablation.py --a24 D:\asl_data\samples\shubert_ablation_24fps.json --a12 D:\asl_data\samples\shubert_ablation_12fps.json --baseline D:\asl_data\samples\shubert_24fps_results.json --out D:\asl_data\samples\shubert_fps_ablation_summary.json
```

## Local CPU benchmark (one short clip)

Weights/space/fairseq live off-repo under `D:\asl_checkpoints\shubert\`: `models\models\`,
`space\`, `fairseq_src\`, `mp_tasks\`, `h2s_val_24fps\`, and a Python 3.10 env `cpu_env\`
(`torch 2.2.0+cpu`, `transformers 4.30.2`, `mediapipe 0.10.21`, `numpy 1.26.4`, `decord 0.6.0`).
That env is a **separate** venv, not the repo's `.venv`.

```powershell
$env:SHUBERT_SPACE='D:\asl_checkpoints\shubert\space'
$env:SHUBERT_FAIRSEQ_SRC='D:\asl_checkpoints\shubert\fairseq_src'
$env:SHUBERT_MODELS_DIR='D:\asl_checkpoints\shubert\models\models'
D:\asl_checkpoints\shubert\cpu_env\Scripts\python.exe scripts\probes\shubert\bench_cpu_one_clip.py `
  --landmarks D:\asl_data\samples\shubert_h2s24_landmarks.pkl.gz `
  --vid bUFsn9GQsCg-8-rgb_front --idx 12 --video-dir D:\asl_checkpoints\shubert\h2s_val_24fps `
  --mp-face D:\asl_checkpoints\shubert\mp_tasks\face_landmarker_v2_with_blendshapes.task `
  --mp-hand D:\asl_checkpoints\shubert\mp_tasks\hand_landmarker.task `
  --threads 4 --out D:\asl_data\samples\shubert_cpu_bench.json
```

`--no-mediapipe` reuses cached landmarks. The script records per-stage wall time and peak RSS
(`psutil ... peak_wset`) and the single predicted sentence. One clip is a feasibility signal,
not a throughput benchmark. The model needs ~5 GB of weights in float32; the box has 16 GB RAM.
