"""The HTTP server: GPM's container contract for a build of `task: video-to-audio` (GPM D180, D331,
D355).

    GET  /health      200 while the server runs (see "Readiness" in the README); 500 once loading failed
    GET  /v1/models   503 until the weights are fetched, verified and loaded; then
                      {"object": "list", "data": [{"id": "hunyuanvideo-foley-xxl", "object": "model"}]}
    POST /v1/predict  {"model": <any>, "inputs": {"video": <base64>, "format": "mp4"|"webm"|"mov",
                       "prompt"?: str, "seed"?: int, "steps"?: int}}
                      -> 200 {"model": ..., "outputs": {"video": <base64>, "seed": int}}

The clip comes back in its own container, its video stream copied, with the sound in it (AAC in
MP4/MOV, Opus in WebM). Status codes are chosen for how GPM's job runner reads them: a 4xx fails the
job (`engine_refused`) — the clip itself is wrong and another machine would refuse it too; a 5xx
is a lost machine and the job is queued again — not loaded yet, or the model failed here.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import secrets
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import media
from .pins import MODEL_ID

ALLOWED_INPUTS = frozenset({"video", "format", "prompt", "seed", "steps"})
#: Steps as GPM takes them (1 to 100, `video_jobs.py`); 50 by default, Tencent's. Tencent's own
#: interface starts at 10, but its sampler runs any count.
MIN_STEPS, MAX_STEPS, DEFAULT_STEPS = 1, 100, 50
#: GPM's own bounds for a job's prompt and seed (`video_jobs.MAX_PROMPT`, `_SEED_MAX`). A long prompt
#: is cut to CLAP's token limit by the model, never refused for its length here.
MAX_PROMPT_CHARS = 4000
MAX_SEED = 2**63 - 1


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


@dataclass
class Settings:
    #: GPM's `videos.foley.max_seconds` (15) — and Tencent's own limit.
    max_seconds: float = 15.0
    min_seconds: float = 1.0
    #: How far past `max_seconds` a clip's container may measure: a clip asked for 15 s can measure
    #: a few hundredths more by its container's rounding.
    seconds_tolerance: float = 0.25
    #: GPM's `videos.foley.max_mb` (32): the clip in, and the clip back, in millions of bytes.
    max_mb: float = 32.0
    #: The most pixels a frame may have (1920 x 1088 by default): Tencent's frame reader keeps every
    #: sampled frame whole in memory, up to 375 of them, so a larger frame can exhaust the machine.
    max_pixels: int = 1920 * 1088
    max_fps: float = 120.0
    #: Answer /health 503 until the model is loaded. Off by default, for a rented machine: GPM gives
    #: it `teardown.max_starting_minutes` (10) to first answer /health 200, which a 15 GB fetch can
    #: pass, and waits on /v1/models answering 503 until loaded (D331). On for an owned machine (the
    #: image's CMD): there GPM's agent takes /health 200 as the build loaded and routes to it.
    health_after_load: bool = False
    weights_dir: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            max_seconds=_env_float("FOLEY_MAX_SECONDS", 15.0),
            min_seconds=_env_float("FOLEY_MIN_SECONDS", 1.0),
            seconds_tolerance=_env_float("FOLEY_SECONDS_TOLERANCE", 0.25),
            max_mb=_env_float("FOLEY_MAX_MB", 32.0),
            max_pixels=int(_env_float("FOLEY_MAX_PIXELS", 1920 * 1088)),
            max_fps=_env_float("FOLEY_MAX_FPS", 120.0),
            health_after_load=os.environ.get("FOLEY_HEALTH_AFTER_LOAD", "0") == "1",
            weights_dir=os.environ.get("FOLEY_WEIGHTS_DIR") or None,
        )

    @property
    def max_bytes(self) -> int:
        return int(self.max_mb * 1_000_000)

    @property
    def max_body_bytes(self) -> int:
        # The clip as base64 (a third more than its bytes) and the request's other fields.
        return self.max_bytes * 4 // 3 + 64 * 1024


class Model(Protocol):
    def load(self, paths: dict[str, Path]) -> None: ...
    def generate(self, video: Path, prompt: str, seed: int, steps: int, wav_out: Path) -> None: ...


@dataclass
class State:
    stage: str = "starting"  # starting, fetching, loading, ready, failed
    error: Optional[str] = None
    since: float = field(default_factory=time.time)

    def to(self, stage: str, error: Optional[str] = None) -> None:
        self.stage, self.error, self.since = stage, error, time.time()


class Refused(Exception):
    def __init__(self, status: int, kind: str, message: str) -> None:
        super().__init__(message)
        self.status, self.kind, self.message = status, kind, message


def _error(status: int, kind: str, message: str, headers: Optional[dict[str, str]] = None) -> JSONResponse:
    return JSONResponse({"error": {"type": kind, "message": message}}, status_code=status, headers=headers)


def create_app(model: Model, settings: Optional[Settings] = None,
               fetch: Optional[Callable[..., dict[str, Path]]] = None, load_at_start: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    state = State()
    run_lock = asyncio.Lock()

    def say(line: str) -> None:
        print(f"[foley] {line}", flush=True)

    def bring_up() -> None:
        try:
            state.to("fetching")
            if fetch is None:
                from .weights import fetch_all
                paths = fetch_all(settings.weights_dir, say=say)
            else:
                paths = fetch(settings.weights_dir, say=say)
            state.to("loading")
            say("loading the model")
            model.load(paths)
            state.to("ready")
            say("ready")
        except BaseException as exc:  # noqa: BLE001 — said on /health, never a silent thread death
            state.to("failed", f"{exc.__class__.__name__}: {exc}"[:500])
            say(f"loading failed: {state.error}")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if load_at_start:
            threading.Thread(target=bring_up, name="foley-load", daemon=True).start()
        yield

    app = FastAPI(title="HunyuanVideo-Foley for GPM", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.foley = state
    app.state.bring_up = bring_up

    @app.get("/health")
    async def health() -> JSONResponse:
        body = {"status": state.stage, "model": MODEL_ID}
        if state.stage == "failed":
            return JSONResponse({**body, "error": state.error}, status_code=500)
        if settings.health_after_load and state.stage != "ready":
            return JSONResponse(body, status_code=503)
        return JSONResponse(body)

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        if state.stage != "ready":
            return _error(503, "not_ready", f"the model is {state.stage}" + (f": {state.error}" if state.error else ""),
                          {"Retry-After": "15"})
        return JSONResponse({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "tencent"}]})

    @app.post("/v1/predict")
    async def predict(request: Request) -> JSONResponse:
        if state.stage != "ready":
            return _error(503, "not_ready", f"the model is {state.stage}", {"Retry-After": "15"})
        try:
            raw = await _read_body(request, settings.max_body_bytes)
            asked = await asyncio.to_thread(_parse, raw, settings)  # tens of MB of base64: off the loop
        except Refused as refused:
            return _error(refused.status, refused.kind, refused.message)
        async with run_lock:  # one clip at a time: GPM gives the machine one worker
            try:
                clip, seed = await asyncio.to_thread(_run, model, asked, settings)
            except Refused as refused:
                return _error(refused.status, refused.kind, refused.message)
            except Exception as exc:  # noqa: BLE001
                said = f"{exc.__class__.__name__}: {exc}"[:500]
                if _broken_card(exc):
                    # A CUDA error other than running out of memory can leave the process's CUDA
                    # context unusable: say so on /health, so the machine is restarted or given up.
                    state.to("failed", f"the card failed during a run: {said}")
                if _machine_fault(exc):
                    return _error(500, "engine_failed", said)  # this machine's: GPM queues the job again
                # Anything else came from reading this clip in Tencent's code: another machine would
                # fail the same way, so the job fails rather than being run three times.
                return _error(422, "clip_not_usable", f"the model could not use this clip: {said}")
        encoded = await asyncio.to_thread(lambda: base64.b64encode(clip).decode("ascii"))
        return JSONResponse({"model": asked["model"], "outputs": {"video": encoded, "seed": seed}})

    return app


async def _read_body(request: Request, most: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > most:
        raise Refused(413, "too_large", f"the request is over {most} bytes")
    held = bytearray()
    async for chunk in request.stream():
        held += chunk
        if len(held) > most:
            raise Refused(413, "too_large", f"the request is over {most} bytes")
    return bytes(held)


def _parse(raw: bytes, settings: Settings) -> dict[str, Any]:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise Refused(400, "invalid_json", "the body is not JSON") from exc
    if not isinstance(body, dict):
        raise Refused(400, "invalid_field", "the body is not a JSON object")
    model = body.get("model")
    if not isinstance(model, str):
        raise Refused(400, "invalid_field", "`model` is required, a string")
    inputs = body.get("inputs")
    if not isinstance(inputs, dict):
        raise Refused(400, "invalid_field", "`inputs` is required, an object")
    unknown = sorted(set(inputs) - ALLOWED_INPUTS)
    if unknown:
        raise Refused(400, "invalid_field", f"inputs not taken: {', '.join(unknown)} "
                                            f"(this model takes {', '.join(sorted(ALLOWED_INPUTS))})")
    fmt = inputs.get("format")
    if fmt not in media.FORMATS:
        raise Refused(400, "invalid_field", "`inputs.format` is required: mp4, webm or mov")
    video = inputs.get("video")
    if not isinstance(video, str) or not video:
        raise Refused(400, "invalid_field", "`inputs.video` is required: the clip as base64")
    if len(video) > settings.max_bytes * 4 // 3 + 8:
        raise Refused(413, "clip_too_large", f"the clip is over {settings.max_mb:g} MB")
    try:
        clip = base64.b64decode(video, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Refused(400, "invalid_field", "`inputs.video` is not base64") from exc
    if not clip:
        raise Refused(400, "invalid_field", "`inputs.video` is empty")
    if len(clip) > settings.max_bytes:
        raise Refused(413, "clip_too_large", f"the clip is over {settings.max_mb:g} MB")
    if not media.matches_format(clip, fmt):
        raise Refused(415, "wrong_format", f"the clip is not {fmt} by its first bytes")
    prompt = inputs.get("prompt")
    if prompt is None:
        prompt = ""  # the model's own: Tencent's code takes an empty prompt
    elif not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARS:
        raise Refused(400, "invalid_field", f"`inputs.prompt` is a string of at most {MAX_PROMPT_CHARS} characters")
    seed = inputs.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**32)
    elif isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise Refused(400, "invalid_field", f"`inputs.seed` is a whole number from 0 to {MAX_SEED}")
    steps = inputs.get("steps")
    if steps is None:
        steps = DEFAULT_STEPS
    elif isinstance(steps, bool) or not isinstance(steps, int) or not MIN_STEPS <= steps <= MAX_STEPS:
        raise Refused(400, "invalid_field", f"`inputs.steps` is a whole number from {MIN_STEPS} to {MAX_STEPS}")
    return {"model": model, "clip": clip, "format": fmt, "prompt": prompt.strip(), "seed": seed, "steps": steps}


def _run(model: Model, asked: dict[str, Any], settings: Settings) -> tuple[bytes, int]:
    """One clip: written to a private directory, measured, given sound, put back together, read."""
    fmt = asked["format"]
    with tempfile.TemporaryDirectory(prefix="foley-") as tmp:
        where = Path(tmp)
        source = where / f"source.{fmt}"
        source.write_bytes(asked["clip"])
        try:
            found = media.probe(source)
        except media.MediaError as exc:
            raise Refused(422, "unreadable_clip", str(exc)) from exc
        seconds = found.seconds
        if found.start > 1.0:
            # Tencent's frame reader counts from time zero and stops at 15 s: a video stream that
            # starts late gives it too few frames, or none.
            raise Refused(422, "unreadable_clip", f"the video stream starts at {found.start:.2f} s, not at 0")
        if found.width * found.height > settings.max_pixels:
            raise Refused(400, "frame_too_large", f"the frames are {found.width}x{found.height}; "
                                                  f"at most {settings.max_pixels} pixels")
        if found.fps > settings.max_fps:
            raise Refused(400, "frame_rate_too_high", f"the clip is {found.fps:.0f} frames a second; "
                                                      f"at most {settings.max_fps:g}")
        if seconds > settings.max_seconds + settings.seconds_tolerance:
            raise Refused(400, "clip_too_long", f"the clip is {seconds:.2f} s; at most {settings.max_seconds:g} s")
        if seconds < settings.min_seconds:
            raise Refused(400, "clip_too_short", f"the clip is {seconds:.2f} s; at least {settings.min_seconds:g} s")
        wav = where / "sound.wav"
        model.generate(source, asked["prompt"], asked["seed"], asked["steps"], wav)
        out = where / f"out.{fmt}"
        try:
            media.mux(source, wav, out, fmt)
        except media.MediaError as exc:
            raise Refused(422, "mux_failed", str(exc)) from exc
        clip = out.read_bytes()
    if len(clip) > settings.max_bytes:
        raise Refused(422, "clip_too_large", f"the clip with its sound is over {settings.max_mb:g} MB")
    if not media.matches_format(clip, fmt):
        raise RuntimeError(f"ffmpeg wrote something that is not {fmt}")
    return clip, asked["seed"]


def _machine_fault(exc: BaseException) -> bool:
    """Whether a failure is this machine's (its card, its memory) rather than the clip's."""
    if isinstance(exc, (MemoryError, OSError)):
        return True
    name = exc.__class__.__name__
    return name == "OutOfMemoryError" or "CUDA" in str(exc) or "cuDNN" in str(exc) or "NCCL" in str(exc)


def _broken_card(exc: BaseException) -> bool:
    """A CUDA error that is not running out of memory: the CUDA context may be lost."""
    text = str(exc)
    return exc.__class__.__name__ != "OutOfMemoryError" and "out of memory" not in text and (
        "CUDA error" in text or "device-side assert" in text or "illegal memory access" in text)
