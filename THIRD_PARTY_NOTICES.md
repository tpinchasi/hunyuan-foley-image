# Third-party components in the image

What the image carries besides this repository's files, and under what terms. The weights are not
in the image; their licences are listed because the container fetches them.

| Component | Where | Licence |
|---|---|---|
| Tencent HunyuanVideo-Foley code, commit `df7b005b5023df2a9b73e1d66dd51d452799884e` | `/opt/hunyuanvideo-foley` | Tencent Hunyuan Community License (not licensed in the EU, the UK or South Korea); see `NOTICE` |
| Synchformer code (inside Tencent's code) | `/opt/hunyuanvideo-foley/hunyuanvideo_foley/models/synchformer` | MIT, Copyright (c) 2024 Vladimir Iashin (`licenses/TENCENT-NOTICE.txt`) |
| DAC-VAE code (inside Tencent's code, adapted from Descript's audio codec) | `.../models/dac_vae` | Tencent's notice lists it under no separate licence; Descript's `descript-audio-codec` is MIT — to confirm (README, open questions) |
| Base image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | the whole base | PyTorch: BSD-3-Clause; NVIDIA CUDA runtime and cuDNN: NVIDIA's licence agreements for redistributable runtime libraries; Ubuntu 22.04 and conda packages: their own licences |
| `ffmpeg` (Ubuntu 22.04 package) | `/usr/bin/ffmpeg`, `/usr/bin/ffprobe` and libraries | LGPL-2.1+ and GPL-2+ (Ubuntu builds it with GPL parts). Source: the Ubuntu archive (`apt-get source ffmpeg`, jammy). Used only to measure clips and to mux; the video stream is copied, never encoded |
| `transformers` at commit `a957b7911a758d54597914b4479fe6e81424d64f` (tag `v4.49.0-SigLIP-2`) | site-packages | Apache-2.0 |
| `descript-audiotools` at commit `348ebf2034ce24e2a91a553e3171cb00c0c71678` | site-packages | MIT |
| Every other Python package | site-packages, as pinned in `requirements.lock` | each its own (permissive: MIT, BSD, Apache-2.0, PSF, MPL-2.0 for `certifi`) — run `pip-licenses` in the image for the full list |

Weights the container fetches at start (not distributed in the image):

| Repository, revision | Licence |
|---|---|
| `tencent/HunyuanVideo-Foley` @ `3abd4e833b95b8db0fc9c687afc52483a48e9a97` | Tencent Hunyuan Community License |
| `google/siglip2-base-patch16-512` @ `a89f5c5093f902bf39d3cd4d81d2c09867f0724b` | Apache-2.0 |
| `laion/larger_clap_general` @ `ada0c23a36c4e8582805bb38fec3905903f18b41` | Apache-2.0 |
