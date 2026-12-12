# hunyuan-foley-image

A container image that runs **Tencent HunyuanVideo-Foley XXL** behind GPM's container contract,
as a build of `task: video-to-audio` (GPM D180, D331, D355, D357). It is given a finished clip and
hands it back with sound that fits what the clip shows. It is meant for a rented NVIDIA card with
24 GB of memory (RTX A6000, A40, RTX 4090, L40S).

GPM ships no image and names no model. This repository belongs to the operator. Its image is named in
the operator's own `pool.yaml`, by digest.

> **Licence territory.** HunyuanVideo-Foley is under the Tencent Hunyuan Community License, which
> **does not apply in the European Union, the United Kingdom or South Korea**. Using it there,
> distributing it there, or showing its output there is unlicensed. See `NOTICE` and
> "Open questions" below about publishing this image publicly.

## The contract as implemented

| Route | Answer |
|---|---|
| `GET /health` | `200 {"status": "fetching" \| "loading" \| "ready", ...}` while the server runs; `500 {"status": "failed", "error": ...}` once fetching or loading has failed, or a CUDA error spoiled the card mid-run. With `--health-after-load` (the image's CMD) or `FOLEY_HEALTH_AFTER_LOAD=1`: `503` until ready |
| `GET /v1/models` | `503` until the weights are fetched, verified and loaded, then `{"object": "list", "data": [{"id": "hunyuanvideo-foley-xxl", ...}]}` |
| `POST /v1/predict` | `{"model": <any string>, "inputs": {"video": <base64>, "format": "mp4"\|"webm"\|"mov", "prompt"?, "seed"?, "steps"?}}` → `200 {"model": ..., "outputs": {"video": <base64>, "seed": n}}`, answered whole as JSON |

- **The clip back** is in the same container as the clip sent, with its first video stream
  **copied, never re-encoded**, and the generated sound in place of any sound it had. The sound
  settings are Tencent's (`media_utils.py`): 48 kHz, two channels (the model's first channel in
  both), 192 kb/s. The codec is AAC in MP4 and MOV, and Opus in WebM, since WebM cannot hold AAC.
  The first bytes are what GPM's runner checks (`ftyp` at byte 5, `qt  ` brand for MOV; an EBML
  header naming `webm`).
- **Bounds**: the clip's **video stream** must be 1 to 15 s long, measured by ffprobe
  (`FOLEY_MAX_SECONDS`, 15, plus 0.25 s for container rounding). It is the video stream's own length
  that counts, not the longest stream's. The stream must start at 0 s (within 1 s), and frames may be
  at most 1920×1088 pixels (`FOLEY_MAX_PIXELS`) at 120 fps (`FOLEY_MAX_FPS`). Tencent's frame reader
  holds every sampled frame whole in memory. The clip may be at most 32 MB, in and out
  (`FOLEY_MAX_MB`, decimal MB as GPM counts them).
- **Fields**: the server accepts the same ranges GPM's router does. `steps` is 1–100 (default 50,
  Tencent's). `seed` is 0–2⁶³−1, random where none is given. `prompt` is up to 4000 characters,
  empty where none is given. CLAP's tokenizer cuts a long prompt at its 512-token limit, because
  Tencent's code does not, and a longer prompt would fail or break the card. Any other input key
  is refused.
- **Status codes follow how GPM's job runner reads them.** A 4xx fails the job (`engine_refused`):
  400 for a bad field or a clip out of bounds, 413 for too large, 415 when the first bytes
  do not match `format`, 422 when the clip cannot be read or Tencent's code fails on it
  (`clip_not_usable`). A 5xx counts as a lost machine and the job is queued again: 503 while
  loading, 500 when the failure is this machine's (CUDA, out of memory). A CUDA error other than
  running out of memory also turns `/health` to 500, since the process's CUDA context may be lost.
- One clip runs at a time (a lock), since GPM gives the machine one worker. Inference runs off the
  event loop, so `/health` still answers during a run.
- The clip is decoded only inside the container. ffprobe and ffmpeg run with time limits and read
  local files only (`-protocol_whitelist file`). PyAV runs inside Tencent's code with no timer, so
  it is bounded by the checks above and by GPM's run limit for the job.

### Readiness

The brief asked for `/health` to answer only once the weights are loaded. GPM needs that on one
kind of machine and the opposite on the other. These rules were read in GPM's code at `43f0972`:
`supervisor/service.py` and `engines/trained.py` for rented machines, and the agent's
`container_engine.py` for owned ones.

- **On an owned machine**, GPM's agent counts the build as loaded once its container runs and
  `/health` answers 200, and the router starts sending jobs. So the **image's CMD** passes
  `--health-after-load`: `/health` answers 503 until the model is loaded.
- **On a rented machine**, a server that has not answered `/health 200` within
  `teardown.max_starting_minutes` (default 10) is destroyed and the machine avoided. The image pull,
  the 15 GB fetch and loading can take longer than that. GPM's readiness gate for a rented container
  build is the next step (D331): `/v1/models` listing a model, then the build's `example` answered.
  Both treat `503` as "not yet" within `max_preparing_minutes`. So the **build's `start`** (below)
  leaves the flag out: `/health` says the server is up, and `/v1/models` says when the model is ready.

## Pins

| What | Pin |
|---|---|
| Tencent code | `github.com/Tencent-Hunyuan/HunyuanVideo-Foley` @ `df7b005b5023df2a9b73e1d66dd51d452799884e` (2025-09-28) |
| Weights | `tencent/HunyuanVideo-Foley` @ `3abd4e833b95b8db0fc9c687afc52483a48e9a97`: `hunyuanvideo_foley.pth` (XXL), `synchformer_state_dict.pth`, `vae_128d_48k.pth` (the DAC-VAE). The XL file is not fetched |
| SigLIP2 | `google/siglip2-base-patch16-512` @ `a89f5c5093f902bf39d3cd4d81d2c09867f0724b` (safetensors) |
| CLAP | `laion/larger_clap_general` @ `ada0c23a36c4e8582805bb38fec3905903f18b41` (`pytorch_model.bin`, a pickle) |
| Synchformer, DAC-VAE | inside Tencent's weights repository (above) |
| Base image | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755` |
| transformers | `huggingface/transformers` @ `a957b7911a758d54597914b4479fe6e81424d64f` (tag `v4.49.0-SigLIP-2`, as Tencent's requirements name it) |
| descript-audiotools | `descriptinc/audiotools` @ `348ebf2034ce24e2a91a553e3171cb00c0c71678` |
| Other Python packages | `requirements.lock`: exact versions with hashes, resolved as of 2025-09-29 (Tencent's commit date) for Python 3.11 on x86_64 |

Every large weight file is checked against the SHA-256 the hub lists for it at the pinned commit
**before anything loads it** (`foley_server/weights.py`). Loading is then done offline
(`HF_HUB_OFFLINE=1`).

Three things are not pinned:

- the build tools pip uses to turn four source-only packages and the two git packages into wheels
  (setuptools from PyPI, in an isolated build environment);
- Ubuntu's `ffmpeg` package (apt);
- `pip`'s own version, which comes from the base image.

**Pickles stay inside the container.** The Tencent weights and CLAP's `pytorch_model.bin` are pickles,
which can run code as they load (`torch.load(weights_only=False)` in Tencent's code). They are only
ever opened inside this container, only after their SHA-256 matches the pin, and never by GPM's own
processes.

## Build and publish

The image is built by this repository's workflow (`.github/workflows/image.yml`) on GitHub's
`amd64` runner, after the tests below pass, and pushed to GitHub Container Registry as
`ghcr.io/tpinchasi/hunyuan-foley:<version>`. It runs when a tag `v<version>` matching
`pyproject.toml` is pushed, or by hand (Actions → image → Run workflow). The run's summary names the
digest. That digest is what GPM is given, since a tag can move.

To build it elsewhere (no GPU needed; on Apple silicon an `amd64` build runs under emulation and is
slow):

```sh
docker buildx build --platform linux/amd64 -t ghcr.io/tpinchasi/hunyuan-foley:0.1.0 .
docker buildx imagetools inspect ghcr.io/tpinchasi/hunyuan-foley:0.1.0   # -> Digest: sha256:<64 hex>
```

The image's `org.opencontainers.image.source` label links the package to this repository. A
package GHCR creates may start **private**; making it public is a change in the package's settings
on GitHub (Package settings → Change visibility).

**Updating the pins.** Run `tools/lock.sh` (needs `uv`) after editing `requirements.in`. To move to
new weights, set the revision and every file's size and SHA-256 in `foley_server/pins.py`, from
`https://huggingface.co/api/models/<repo>/revision/<commit>?blobs=true`.

## The GPM catalog entry

This goes in the operator's own `pool.yaml`, not in GPM's repository:

```yaml
models:
  clip-sound:
    variants:
      - tag: "ghcr.io/tpinchasi/hunyuan-foley@sha256:<digest from imagetools inspect>"
        engine: container
        task: video-to-audio
        serves: [video]
        port: 8080
        needs: { memory_gb: 24, card: true }    # XXL takes about 20 GB of card memory (Tencent's README)
        accelerators: [cuda]
        # A rented machine runs this, not the image's CMD. GPM reaches the port over its SSH
        # forward to 127.0.0.1, so nothing needs to listen on the machine's network.
        start: ["/opt/conda/bin/python3", "-m", "foley_server", "--port", "8080", "--host", "127.0.0.1"]
        # Optional (D331): paste examples/example.json's object here. A rented machine is then ready
        # only once it has made one 2 s clip's sound, which proves the card, the weights and the muxer.
        example: { video: "<base64 from examples/example.json>", format: mp4, prompt: "a soft click", seed: 1, steps: 10 }

pool:
  videos:
    foley: { max_seconds: 15, max_mb: 32 }
```

- **Card**: 24 GB (RTX A6000 48 GB, A40 48 GB, RTX 4090 24 GB and L40S 48 GB all fit). The image
  uses CUDA 12.4, so the host driver must support CUDA 12.4 (driver 550 or later).
- **Disk**: the unpacked image (about 8.5 GB) plus the weights (15.1 GB), plus the compressed
  layers while Docker pulls (4.06 GB) and room for clips. Rent with
  `offer_policy.min_disk_gb` of **at least 40, 50 to be safe**. On RunPod, the weights land on
  the **container disk** (`/opt/foley/weights`), not the kept volume (see "Open questions").
- **Host memory**: Tencent's code loads each pickle into host memory before moving it to the card.
  The 10.3 GB XXL file sets the peak, so allow about 24 GB of RAM. On GPM's owned machines the
  agent uses `needs.memory_gb` as the container's memory limit (D180).
- **Start time**: the image pull (4.06 GB), then the weights fetch (15.1 GB), the hashing
  (about a minute) and loading. Allow `max_preparing_minutes` of at least 20 to 30.

## Size estimates

| | Compressed (pulled) | On disk |
|---|---|---|
| Base `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | 3.34 GB (measured: the manifest's layers) | about 7.5 GB (estimate) |
| Added: Python wheels (0.24 GB of wheels, measured from PyPI for the lock), transformers, ffmpeg, Tencent's code | about 0.35 GB | about 1 GB |
| **Image** | **4.06 GB** (measured: 0.1.0's manifest) | **about 8.5 GB** |
| **Weights, fetched at start** | **15.06 GB** (exact: Tencent 12.74, SigLIP2 1.54, CLAP 0.78) | 15.06 GB |

## Tests

These run on a processor with no weights, no PyTorch and no network. The model is replaced by a
stand-in, and ffmpeg and ffprobe muxing run for real:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python fastapi==0.117.1 starlette==0.48.0 pydantic==2.11.9 httpx pytest
.venv/bin/python -m pytest -q
```

## Open questions

1. **A public image and the licence territory.** Section 3 allows distribution "exclusively in
   the Territory", and section 5(c) forbids distribution outside it. Anyone can pull a public GHCR
   image from the EU, the UK or South Korea. The image holds Tencent's inference code, which is
   "Tencent Hunyuan" material, though it holds no weights. A **private** image, which GPM supports
   with a registry login (D183), would avoid this. The owner chose GitHub with this in view
   (2026-12-12); the image's description and this README say the territory.
2. **Readiness, split by machine kind** (CMD strict, rented `start` lenient): this rests on GPM's code
   as read, and has not been watched on either kind of machine. The alternative is one strict
   behaviour everywhere, with `teardown.max_starting_minutes` raised to about 30 for this pool.
3. **RunPod disk**: GPM sizes a container build's container disk from the image. These weights are
   fetched inside the container, not through GPM's `weights` field. That field follows `main`, takes
   one repository and cannot pin a revision, so it could not carry three pinned repositories. Does
   GPM give RunPod's container disk enough room for an extra 15 GB?
4. **A failed load on an owned machine**: `/health` turns 500, and GPM's agent recreates the
   container. The weights live in the container's writable layer, so they would be fetched again,
   15 GB at a time. GPM's `weights` field mounts a fetched directory read-only, but it can pin no
   revision and the server does not read it. A volume for `/opt/foley/weights` is not something GPM
   offers a container build. Owned machines are a secondary use here, since the owner rents for
   this model.
5. **The wrapper's licence**: MIT for this repository's own files, with `tpinchasi` as the copyright
   holder. The DAC-VAE code's own licence (Descript's original is MIT) is not
   restated in Tencent's notice and should be confirmed.
6. **Not yet run on a card**: the image is built (0.1.0, `sha256:a9406ca47b1e646bc8bdf7f41a41ba634c63231e2897baf3a4c2a7b5c50793f6`,
   4.06 GB compressed, built 2026-12-12), but the model has not run in it. The lock was resolved
   against Tencent's code date and has not been tested on a card. The first live run is a
   capped rented check.
