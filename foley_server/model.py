"""HunyuanVideo-Foley XXL, loaded from the pinned weights and run on one clip.

NOTICE (Tencent Hunyuan Community License, section 3(b)): `load()` below is adapted from
`hunyuanvideo_foley/utils/model_utils.py::load_model` in Tencent's repository at commit
df7b005b5023df2a9b73e1d66dd51d452799884e. Changed: the SigLIP2 and CLAP encoders are loaded from
local snapshots at pinned revisions instead of by hub name (so nothing is fetched while loading and
the bytes are the verified ones); the CLAP tokenizer cuts a prompt at its 512-token limit; the XXL
configuration and weights only; no offload mode.
`generate()` follows that repository's `infer.py::infer`. Tencent's own files are used unmodified.

Imported only in the image: it needs PyTorch, CUDA and Tencent's code (`/opt/hunyuanvideo-foley`).
"""

from __future__ import annotations

import functools
import os
import random
from pathlib import Path
from typing import Any

from .pins import CLAP, CONFIG_PATH, FOLEY_WEIGHTS_FILE, SIGLIP2, TENCENT_WEIGHTS


class HunyuanFoley:
    """The real model. `load()` once at start; `generate()` one clip at a time (the server holds a lock)."""

    def __init__(self) -> None:
        self.model_dict: Any = None
        self.cfg: Any = None

    def load(self, paths: dict[str, Path]) -> None:
        # Nothing may be fetched from here on: the weights are on disk and verified.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from torchvision import transforms
        from torchvision.transforms import v2
        from transformers import AutoModel, AutoTokenizer, ClapTextModelWithProjection

        from hunyuanvideo_foley.models.dac_vae.model.dac import DAC
        from hunyuanvideo_foley.models.hifi_foley import HunyuanVideoFoley
        from hunyuanvideo_foley.models.synchformer import Synchformer
        from hunyuanvideo_foley.utils.config_utils import AttributeDict, load_yaml
        from hunyuanvideo_foley.utils.model_utils import load_state_dict

        if not torch.cuda.is_available():
            # Tencent's Synchformer step calls `.cuda()` itself: there is no processor path.
            raise RuntimeError("no CUDA device is visible to the container")
        device = torch.device("cuda:0")
        tencent = paths[TENCENT_WEIGHTS.repo_id]
        siglip2_dir = paths[SIGLIP2.repo_id]
        clap_dir = paths[CLAP.repo_id]

        cfg = load_yaml(CONFIG_PATH)
        foley_model = HunyuanVideoFoley(cfg, dtype=torch.bfloat16, device=device).to(device=device, dtype=torch.bfloat16)
        # A pickle (torch.load, weights_only=False in Tencent's code): verified by SHA-256 before this.
        foley_model = load_state_dict(foley_model, str(tencent / FOLEY_WEIGHTS_FILE))
        foley_model.eval()

        dac_model = DAC.load(str(tencent / "vae_128d_48k.pth"))  # a pickle, verified
        dac_model = dac_model.to(device)
        dac_model.requires_grad_(False)
        dac_model.eval()

        siglip2_preprocess = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        siglip2_model = AutoModel.from_pretrained(str(siglip2_dir)).to(device).eval()

        clap_tokenizer = AutoTokenizer.from_pretrained(str(clap_dir))
        # Tencent's `encode_text_feat` tokenizes with no truncation, so a prompt past CLAP's 512
        # positions fails — or trips a device-side assert that spoils the CUDA context for every later
        # job. The tokenizer it is handed cuts at that limit; Tencent then keeps the first 77 tokens'
        # features as before (`text_length`).
        limit = clap_tokenizer.model_max_length if 0 < clap_tokenizer.model_max_length <= 512 else 512
        clap_tokenizer = functools.partial(clap_tokenizer, truncation=True, max_length=limit)
        clap_model = ClapTextModelWithProjection.from_pretrained(str(clap_dir)).to(device)  # a pickle, verified

        syncformer_preprocess = v2.Compose([
            v2.Resize(224, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(224),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        syncformer_model = Synchformer()
        syncformer_model.load_state_dict(
            torch.load(str(tencent / "synchformer_state_dict.pth"), weights_only=False, map_location="cpu"))  # verified
        syncformer_model = syncformer_model.to(device).eval()

        self.model_dict = AttributeDict({
            "foley_model": foley_model,
            "dac_model": dac_model,
            "siglip2_preprocess": siglip2_preprocess,
            "siglip2_model": siglip2_model,
            "clap_tokenizer": clap_tokenizer,
            "clap_model": clap_model,
            "syncformer_preprocess": syncformer_preprocess,
            "syncformer_model": syncformer_model,
            "device": device,
        })
        self.cfg = cfg

    def generate(self, video: Path, prompt: str, seed: int, steps: int, wav_out: Path) -> None:
        """The sound for `video`, written to `wav_out` at the model's own rate (48 kHz)."""
        import numpy as np
        import torch
        import torchaudio

        from hunyuanvideo_foley.utils.feature_utils import feature_process
        from hunyuanvideo_foley.utils.model_utils import denoise_process

        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        visual_feats, text_feats, audio_len_in_s = feature_process(
            str(video), prompt, self.model_dict, self.cfg, neg_prompt=None)
        audio, sample_rate = denoise_process(
            visual_feats, text_feats, audio_len_in_s, self.model_dict, self.cfg,
            guidance_scale=4.5, num_inference_steps=steps)
        torchaudio.save(str(wav_out), audio[0], sample_rate)
        del visual_feats, text_feats, audio
        torch.cuda.empty_cache()
