# syntax=docker/dockerfile:1
# Training environment for the LeRobot Viam custom training script. Build from the repo root:
#   docker buildx build --platform linux/amd64 -f container/Dockerfile \
#     --secret id=hf_token,src=$HOME/.cache/huggingface/token -t viam-lerobot-training:dev --load .
# Viam ignores ENTRYPOINT/CMD but keeps ENV; it needs bash, python3 and pip on PATH.
# Torch wheels bundle the CUDA runtime; the host driver is mounted by the NVIDIA runtime.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ARG LEROBOT_REF=02655292cdadd7dd2f8fc5daa31a7437b44354ee
# Pin the same converter revision as requirements-lerobot.txt.
ARG CONVERTER_REF=336635d782d4df4dbc824b846043731b340e60c6

# torchcodec's cu128 build dlopens libpython3.12 and NPP (libnppicc.so.12), which torch doesn't ship.
# NVIDIA_DISABLE_REQUIRE: skip the base image's driver-branch check; torch bundles its CUDA runtime.
# /usr/local/nvidia: Google's GPU nodes (Viam cloud training) mount the driver there.
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:/usr/local/nvidia/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/opt/torch \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    NVIDIA_DISABLE_REQUIRE=1 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/opt/venv/lib/python3.12/site-packages/nvidia/npp/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libpython3.12t64 ffmpeg libgl1 libglib2.0-0 git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

# LeRobot at this commit no longer pins a torch index, so plain PyPI would give a CUDA 13 torch:
# torch/torchvision come from the cu128 index (inside LeRobot's torch>=2.7,<2.16 range), with the
# torchcodec release that matches torch 2.11.
RUN test -n "$CONVERTER_REF" \
    && pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
        "lerobot[training,peft,smolvla,pi,cosmos3,groot] @ git+https://github.com/huggingface/lerobot@${LEROBOT_REF}" \
        torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.1 \
        "nvidia-npp-cu12==12.3.3.*" \
        "viam-sequence-to-lerobot @ git+https://github.com/viam-labs/viam-sequence-to-lerobot@${CONVERTER_REF}" \
        "google-cloud-storage>=2.14" \
        pytest

# ACT's ResNet18 backbone weights, so jobs don't download them on GPU time.
RUN python3 -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')" \
    && python3 -c "import torchcodec.decoders"  # fails the build if libtorchcodec cannot load

# model.launch swaps ViamLogger in for lerobot_train.TrackioLogger: fail the build if that seam moves.
RUN python3 -c "import lerobot.scripts.lerobot_train as t; assert hasattr(t, 'TrackioLogger')"

# Jobs download checkpoints (lerobot/pi05_base, ~15 GB) into this cache, so it is writable. Each RUN makes
# only what it added writable: a chmod -R copies every file it touches into a new layer, and once
# re-copied the 4 GB SmolVLM2 cache twice (17 GB image instead of 9).
# Build with: --secret id=hf_token,src=$HOME/.cache/huggingface/token
ENV HF_HOME=/opt/hf

# smolvla loads its VLM weights (load_vlm_weights=true, config.vlm_model_name) from this repo at
# job start; cache it so jobs never download it on GPU time. Its onnx/ exports (5.9 GB) are unused.
RUN python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('HuggingFaceTB/SmolVLM2-500M-Video-Instruct', ignore_patterns=['onnx/*'])" \
    && find /opt/hf ! -perm -a+rw -exec chmod a+rwX {} +

# pi0/pi05 tokenize task text with PaliGemma's tokenizer, which is gated on Hugging Face. LeRobot
# loads 'google/paligemma-3b-pt-224' with no revision, so cache the default branch; jobs (which have
# no token) must never ask the gated repo. The second RUN loads it as a job does, no token.
RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python3 -c "from transformers import AutoTokenizer; \
AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224', use_fast=True, padding_side='right')"
RUN python3 -c "from transformers import AutoTokenizer; \
AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224', use_fast=True, padding_side='right')" \
    && find /opt/hf ! -perm -a+rw -exec chmod a+rwX {} +

# Cosmos3 loads its tokenizer with AutoTokenizer.from_pretrained('nvidia/Cosmos3-Nano' or
# '-Edge') (processor_cosmos3.py). Neither repo is gated, so no token; cache both for jobs.
# The reload runs offline, as the cache must be complete.
RUN python3 -c "from transformers import AutoTokenizer; \
[AutoTokenizer.from_pretrained(r) for r in ('nvidia/Cosmos3-Nano', 'nvidia/Cosmos3-Edge')]" \
    && HF_HUB_OFFLINE=1 python3 -c "from transformers import AutoTokenizer; \
[AutoTokenizer.from_pretrained(r) for r in ('nvidia/Cosmos3-Nano', 'nvidia/Cosmos3-Edge')]" \
    && find /opt/hf ! -perm -a+rw -exec chmod a+rwX {} +
# GR00T N1.7 builds from nvidia/GR00T-N1.7-3B (weights, statistics, processor config; not gated) and
# loads its tokenizer and image/video processors from nvidia/Cosmos-Reason2-2B, which is gated. The
# backbone itself is built from a config in LeRobot, so only Cosmos-Reason2's processor files are
# cached, not its weights. GR00T's own weights (6.9 GB) are left out too, so other policies' jobs don't
# pull them: a groot job downloads them at start, online, before its offline child (model.training.local_base).
# The reload runs offline and without a token, as a job does.
RUN python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('nvidia/GR00T-N1.7-3B', ignore_patterns=['*.safetensors'])" \
    && find /opt/hf ! -perm -a+rw -exec chmod a+rwX {} +
RUN --mount=type=secret,id=hf_token,required=true \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('nvidia/Cosmos-Reason2-2B', allow_patterns=['*.json', '*.txt', '*.jinja'])"
RUN HF_HUB_OFFLINE=1 python3 -c "from lerobot.policies.groot.processor_groot import _build_n1_7_processor; \
_build_n1_7_processor()" \
    && find /opt/hf ! -perm -a+rw -exec chmod a+rwX {} +
COPY container/GEMMA_TERMS.txt /opt/licenses/GEMMA_TERMS.txt
