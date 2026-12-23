"""Set up a fresh Colab T4 runtime for the GPU-only SHuBERT probe / fps ablation.

Run this INSIDE the Colab kernel (e.g. ``colab exec -s <session> -f setup_colab_gpu.py --timeout 0``).
It downloads the third-party SHuBERT Space code and weights from Hugging Face,
clones fairseq v0.12.2 (pure-Python path), creates a Python 3.10 env under
/content/shubert_env with the pinned versions that worked on 2026-12-23 and
verifies the important imports.  Nothing here is uploaded to git: weights and
the env live only on the disposable Colab disk.

This script deliberately does NOT download any How2Sign or CSK data; upload the
five 24 fps H2S clips, csk_walkthrough.mp4 and the cached landmark pickles
separately (see README.md).
"""
import hashlib
import os
import shlex
import subprocess
import time

EXPECTED_SHA256 = {
    "models/checkpoint-11625/pytorch_model.bin":
        "cb605058abf7fd50b80f055fe8a6e271ed64f04ef7b1b450c7a364f88495526a",
    "models/byt5_base/pytorch_model.bin":
        "4651bb6e44016ece08e5c614478da3c6b919191019764d7a43ff78d586e254a6",
    "models/dinov2face.pth": "ebf07e5720a2ccbee559a89f2a8afd7b85ba14bf9ff156842cefb3de5be59bcb",
    "models/dinov2hand.pth": "c6ffaf9fbf57b906a5f288b8dbbbeb8651a5cf7a37623fa284cb8e56bf640d85",
}


def run(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"rc={p.returncode}", flush=True)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return p.returncode


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    t0 = time.time()

    # 1. Space code + model weights (skip optimizer/scheduler/rng files).
    dl = r'''
import os, time
from huggingface_hub import hf_hub_download

t0 = time.time()
os.makedirs("/content/shubert_space", exist_ok=True)
os.makedirs("/content/shubert_models", exist_ok=True)
for f in ["inference.py", "shubert.py", "body_features.py", "crop_face.py",
          "crop_hands.py", "dinov2_features.py", "attention.py", "block.py"]:
    hf_hub_download("ShesterG/TTIC-SHuBERT-ASLVideo-to-EnglishText", f,
                    repo_type="space", local_dir="/content/shubert_space")
for f in [
    "models/dinov2face.pth", "models/dinov2hand.pth",
    "models/byt5_base/config.json", "models/byt5_base/generation_config.json",
    "models/byt5_base/special_tokens_map.json", "models/byt5_base/tokenizer_config.json",
    "models/byt5_base/pytorch_model.bin",
    "models/checkpoint-11625/config.json", "models/checkpoint-11625/generation_config.json",
    "models/checkpoint-11625/pytorch_model.bin", "models/checkpoint-11625/trainer_state.json",
]:
    hf_hub_download("ShesterG/SHuBERT", f, repo_type="model", local_dir="/content/shubert_models")
print(f"SHuBERT code + weights downloaded in {time.time()-t0:.1f}s", flush=True)
'''
    open("/content/_dl_shubert.py", "w").write(dl)
    run("python3 /content/_dl_shubert.py")

    # 2. Pure-Python fairseq v0.12.2 source (no compiled wheel needed for inference).
    if not os.path.isdir("/content/fairseq_src"):
        run("git clone --depth 1 --branch v0.12.2 https://github.com/facebookresearch/fairseq.git /content/fairseq_src")

    # 3. micromamba Python 3.10 env with the pinned stack that worked for the 24 fps run.
    if not os.path.exists("/content/bin/micromamba"):
        run("mkdir -p /content/bin && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /content bin/micromamba")
    env_dir = "/content/shubert_env"
    if not os.path.exists(f"{env_dir}/bin/python"):
        run(f"/content/bin/micromamba create -y -p {env_dir} python=3.10 pip -c conda-forge")
    py = f"{env_dir}/bin/python"
    pip = f"{env_dir}/bin/pip"
    run(f'{pip} install -q "pip<24.1" "setuptools<70" wheel cython')
    run(f"{pip} install -q torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121")
    run(f'{pip} install -q "numpy==1.24.3" "transformers==4.30.2" "tokenizers==0.13.3" '
        f'"einops==0.8.0" "opencv-python-headless==4.11.0.86" "pillow" "tqdm" '
        f'"protobuf>=4.25,<5" "omegaconf>=2.0,<2.1" "hydra-core>=1.0,<1.1" "regex" '
        f'"sacrebleu" "bitarray" "cffi" "portalocker" "decord==0.6.0"')

    # 4. Verify imports + CUDA.
    code = (
        "import sys; sys.path.insert(0, '/content/fairseq_src'); "
        "import torch, torchvision, transformers, fairseq, cv2, einops, numpy; "
        "print('READY', torch.__version__, torchvision.__version__, transformers.__version__, "
        "fairseq.__version__, numpy.__version__, 'cuda:', torch.cuda.is_available())"
    )
    run(f"{py} -c {shlex.quote(code)}")

    # 5. Verify the exact weights bytes against the Hugging Face LFS sha256 values.
    for rel, want in EXPECTED_SHA256.items():
        path = os.path.join("/content/shubert_models", rel)
        got = sha256(path)
        ok = got == want
        print(f"SHA256 {'OK ' if ok else 'MISMATCH'} {rel} {got} ({os.path.getsize(path)} bytes)", flush=True)
        if not ok:
            raise SystemExit(f"sha256 mismatch for {rel}")
    print(f"SETUP DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
