"""Everything the image fetches or runs, pinned.

The code is fixed when the image is built (Dockerfile). The weights are fetched when the container
starts, from these repositories at these commits, and every large file is checked against the
SHA-256 the hub lists for it at that commit before anything loads it — the Tencent files are
pickles, which run code as they load, so a file that is not the one pinned is never opened.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Tencent's code, copied into the image at build time (Dockerfile `TENCENT_COMMIT`).
TENCENT_REPO = "https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley"
TENCENT_COMMIT = "df7b005b5023df2a9b73e1d66dd51d452799884e"  # 2025-09-28, "[update] README.md"

#: Where the image puts Tencent's code (Dockerfile).
TENCENT_DIR = "/opt/hunyuanvideo-foley"
#: The XXL model's configuration, from Tencent's code at the commit above.
CONFIG_PATH = f"{TENCENT_DIR}/configs/hunyuanvideo-foley-xxl.yaml"
#: The XXL model's weights file in the hub repository (`load_model`'s mapping for "xxl").
FOLEY_WEIGHTS_FILE = "hunyuanvideo_foley.pth"


@dataclass(frozen=True)
class HubFile:
    name: str
    size: int
    #: The LFS object's SHA-256 at the pinned commit; None for a small text file the hub keeps in git.
    sha256: str | None = None


@dataclass(frozen=True)
class HubRepo:
    repo_id: str
    revision: str  # the full commit
    files: tuple[HubFile, ...]

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


#: The model itself: XXL's network, the DAC-VAE and the Synchformer (all pickles). The XL file
#: (`hunyuanvideo_foley_xl.pth`, 5.85 GB) is not fetched.
TENCENT_WEIGHTS = HubRepo(
    "tencent/HunyuanVideo-Foley",
    "3abd4e833b95b8db0fc9c687afc52483a48e9a97",  # 2025-09-29
    (
        HubFile("hunyuanvideo_foley.pth", 10_301_204_679,
                "2900021f8ee562a8175b2f1a3fafb06b9e9e848f11f4c6d4d5d72e126f7c0475"),
        HubFile("synchformer_state_dict.pth", 950_058_171,
                "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c"),
        HubFile("vae_128d_48k.pth", 1_486_465_965,
                "07e6139ff33bd21ba8a7a7f40ed24aab13ac0d100cd686f8a9f3e03dc5251cb1"),
        HubFile("LICENSE", 15_544),
        HubFile("NOTICE", 2_533),
    ),
)

#: The visual encoder Tencent's `load_model` names (`google/siglip2-base-patch16-512`): safetensors.
SIGLIP2 = HubRepo(
    "google/siglip2-base-patch16-512",
    "a89f5c5093f902bf39d3cd4d81d2c09867f0724b",  # 2025-02-21
    (
        HubFile("config.json", 276),
        HubFile("model.safetensors", 1_503_344_520,
                "fe0e601c625e69eed8e73500d39e9b6164403fe03db8048e87913c3cefbbb3fe"),
        HubFile("preprocessor_config.json", 394),
        HubFile("special_tokens_map.json", 636),
        HubFile("tokenizer.json", 34_363_039,
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
        HubFile("tokenizer.model", 4_241_003,
                "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2"),
        HubFile("tokenizer_config.json", 47_164),
    ),
)

#: The text encoder Tencent's `load_model` names (`laion/larger_clap_general`): a pickle
#: (`pytorch_model.bin`), the only format that repository has.
CLAP = HubRepo(
    "laion/larger_clap_general",
    "ada0c23a36c4e8582805bb38fec3905903f18b41",  # 2023-10-31
    (
        HubFile("config.json", 643),
        HubFile("merges.txt", 456_318),
        HubFile("preprocessor_config.json", 541),
        HubFile("pytorch_model.bin", 776_444_665,
                "314eb00cce6ad68d25237b8446b659ccdb136ed4672c1bca470f142f72455026"),
        HubFile("special_tokens_map.json", 280),
        HubFile("tokenizer.json", 2_108_774),
        HubFile("tokenizer_config.json", 1_362),
        HubFile("vocab.json", 798_293),
    ),
)

ALL_REPOS = (TENCENT_WEIGHTS, SIGLIP2, CLAP)

#: What the model is listed as on `/v1/models` (one image a machine: GPM reads whatever it lists).
MODEL_ID = "hunyuanvideo-foley-xxl"
