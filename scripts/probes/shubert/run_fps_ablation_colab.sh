#!/usr/bin/env bash
# 12 vs 24 fps frame-drop ablation for SHuBERT checkpoint-11625 (GPU only, cached 24 fps landmarks).
# Run inside Colab after setup_colab_gpu.py and after uploading:
#   shubert_h2s24_landmarks.pkl.gz, shubert_csk24_landmarks.pkl.gz, run_shubert_gpu.py,
#   probe_data/h2s_val_24fps/*.mp4, probe_data/csk_walkthrough.mp4
# No shuffle/zero controls here (ctrl-every is huge): the 24 fps controls already exist
# in shubert_24fps_results.json.  Both strides are run so the 24 fps main predictions
# can be checked for exact reproduction against the original run.
set -euo pipefail
cd /content
PY=/content/shubert_env/bin/python
LM="--landmarks /content/shubert_h2s24_landmarks.pkl.gz,/content/shubert_csk24_landmarks.pkl.gz --ctrl-every 100000"
echo "START $(date -Is)"
MPLBACKEND=Agg $PY -u /content/run_shubert_gpu.py $LM --stride 2 --out /content/shubert_ablation_12fps.json > /content/ablation_12fps.log 2>&1
echo "12fps done $(date -Is)"
MPLBACKEND=Agg $PY -u /content/run_shubert_gpu.py $LM --stride 1 --out /content/shubert_ablation_24fps.json > /content/ablation_24fps.log 2>&1
echo "24fps done $(date -Is)"
echo "ABLATION_DONE $(date -Is)"
