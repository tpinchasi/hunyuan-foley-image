# syntax=docker/dockerfile:1.7
#
# HunyuanVideo-Foley XXL behind GPM's container contract (task video-to-audio), for linux/amd64
# with an NVIDIA card (CUDA 12.4: RTX A6000, A40, RTX 4090, L40S and the like; 24 GB of card memory).
#
# No weights are in the image: the server fetches them at start, at pinned revisions, and checks
# each file's SHA-256 before loading it (foley_server/pins.py, weights.py).
#
#   docker buildx build --platform linux/amd64 -t ghcr.io/tpinchasi/hunyuan-foley:0.1.0 .

# PyTorch 2.5.1, CUDA 12.4, cuDNN 9, Ubuntu 22.04, Python 3.11 (conda, /opt/conda). Pinned by
# digest: the tag's linux/amd64 manifest as Docker Hub served it on 2026-12-12 (a single-platform
# manifest, about 3.34 GB compressed). PyTorch 2.5 rather than 2.6+: from 2.6 `torch.load` defaults
# to weights_only=True, which the DAC-VAE's loader (descript-audiotools) does not ask to turn off.
ARG BASE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755

# ---------------------------------------------------------------------------------------------
# Build stage: Tencent's code at its pinned commit, and every Python package as a wheel — the
# PyPI ones checked against requirements.lock's hashes, the two git ones built at full commits.
FROM --platform=linux/amd64 ${BASE} AS build

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ARG TENCENT_REPO=https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley
ARG TENCENT_COMMIT=df7b005b5023df2a9b73e1d66dd51d452799884e
RUN git init -q /src/hunyuan \
 && cd /src/hunyuan \
 && git remote add origin "$TENCENT_REPO" \
 && git fetch -q --depth 1 origin "$TENCENT_COMMIT" \
 && git checkout -q --detach FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$TENCENT_COMMIT" \
 && mkdir -p /out/hunyuanvideo-foley \
 && cp -r hunyuanvideo_foley configs LICENSE NOTICE README.md /out/hunyuanvideo-foley/

COPY requirements.lock requirements-git.txt /src/
# Four locked packages publish only a source archive (antlr4-python3-runtime, argbind, julius,
# randomname) and the two git ones are source too: pip builds them here, each archive checked
# against its hash (the git ones by commit), in an isolated build environment whose setuptools
# pip takes from PyPI — the build tools are the one unpinned input (README, "Pins").
RUN python -m pip wheel --no-cache-dir --no-deps --require-hashes -w /wheels -r /src/requirements.lock \
 && python -m pip wheel --no-cache-dir --no-deps -w /wheels -r /src/requirements-git.txt

# ---------------------------------------------------------------------------------------------
FROM --platform=linux/amd64 ${BASE}

ARG TENCENT_COMMIT=df7b005b5023df2a9b73e1d66dd51d452799884e
LABEL org.opencontainers.image.title="hunyuan-foley" \
      org.opencontainers.image.description="HunyuanVideo-Foley XXL (Tencent) behind GPM's container contract, task video-to-audio. Weights not included. Tencent Hunyuan Community License: not licensed in the EU, the UK or South Korea." \
      org.opencontainers.image.licenses="LicenseRef-Tencent-Hunyuan-Community AND MIT" \
      org.opencontainers.image.source="https://github.com/tpinchasi/hunyuan-foley-image" \
      org.opencontainers.image.base.name="docker.io/pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime" \
      org.opencontainers.image.base.digest="sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755" \
      io.github.tencent-hunyuan.hunyuanvideo-foley.commit="${TENCENT_COMMIT}"

# ffmpeg and ffprobe: measuring the clip and putting the sound in (AAC, Opus), as Tencent's
# media_utils.py does. Ubuntu 22.04's package (4.4.x); apt versions are not pinned (README).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /wheels /tmp/wheels
RUN python -m pip install --no-cache-dir --no-index --no-deps /tmp/wheels/*.whl \
 && rm -rf /tmp/wheels

COPY --from=build /out/hunyuanvideo-foley /opt/hunyuanvideo-foley
COPY foley_server /opt/foley/foley_server
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /opt/foley/
COPY licenses /opt/foley/licenses

# Importable from any working directory, with no environment needed: GPM starts a rented
# machine's server from its own start-up script (D183), whose environment is not the image's.
RUN site="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && printf '/opt/foley\n/opt/hunyuanvideo-foley\n' > "$site/foley.pth" \
 && mkdir -p /opt/foley/weights /opt/foley/hf

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/foley/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FOLEY_WEIGHTS_DIR=/opt/foley/weights

# What GPM asks of an image it rents (D180): python3 and sh. And the whole stack importing —
# PyTorch from the base at the version the lock was resolved against, Tencent's modules, the server.
RUN command -v python3 && command -v sh && command -v ffmpeg && command -v ffprobe \
 && cd / && python3 -c "import torch, torchvision, torchaudio; \
assert torch.__version__.startswith('2.5.1'), torch.__version__; \
assert torchvision.__version__.startswith('0.20.1'), torchvision.__version__; \
assert torchaudio.__version__.startswith('2.5.1'), torchaudio.__version__; \
import transformers, audiotools, diffusers, timm, av, huggingface_hub, fastapi, uvicorn; \
from transformers import ClapTextModelWithProjection, AutoModel; \
import hunyuanvideo_foley.models.hifi_foley, hunyuanvideo_foley.models.synchformer, \
hunyuanvideo_foley.models.dac_vae.model.dac, hunyuanvideo_foley.utils.feature_utils, \
hunyuanvideo_foley.utils.model_utils; \
import foley_server.app, foley_server.model, foley_server.weights; print('imports ok')" \
 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q " aac " \
 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -q ' libopus '

EXPOSE 8080
# On GPM's owned machines the agent runs the image as built: listen inside the container (the
# agent publishes the port on the machine's loopback), and answer /health only once the model is
# loaded, since the agent takes /health 200 as the build loaded. A rented machine runs the build's
# `start` instead (README).
CMD ["python3", "-m", "foley_server", "--port", "8080", "--health-after-load"]
