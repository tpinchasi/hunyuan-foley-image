"""The server's routes against GPM's container contract, with the model stubbed: runs on a
processor with no weights, no PyTorch and no network. Needs ffmpeg and ffprobe on PATH (the real
muxing is exercised); skipped without them."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from foley_server.app import Settings, create_app
from foley_server.pins import MODEL_ID

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                reason="ffmpeg and ffprobe are needed")


def make_clip(path: Path, seconds: float, fmt: str, with_audio: bool = False, size: str = "96x64",
              audio_seconds: float | None = None) -> bytes:
    """A small test clip: a test pattern, 25 fps, encoded with FFmpeg's own LGPL encoders."""
    video = {"mp4": ["-c:v", "mpeg4"], "mov": ["-c:v", "mpeg4"], "webm": ["-c:v", "libvpx", "-b:v", "200k"]}[fmt]
    audio = (["-f", "lavfi", "-i", f"sine=frequency=440:duration={audio_seconds or seconds}"] if with_audio else [])
    acodec = (["-c:a", "libopus" if fmt == "webm" else "aac"] if with_audio else [])
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration={seconds}", *audio,
                    *video, *acodec, "-f", fmt, str(path)], check=True)
    return path.read_bytes()


def probe(data: bytes, tmp: Path) -> dict:
    p = tmp / "probe.bin"
    p.write_bytes(data)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
                         capture_output=True, check=True)
    return json.loads(out.stdout)


class StubModel:
    """Stands in for HunyuanFoley: `load` waits for a go, `generate` writes a 48 kHz mono tone."""

    def __init__(self, fail_load: bool = False, fail_run: bool = False) -> None:
        self.go = threading.Event()
        self.fail_load, self.fail_run = fail_load, fail_run
        self.calls: list[dict] = []

    def load(self, paths):
        self.go.wait(10)
        if self.fail_load:
            raise RuntimeError("no CUDA device is visible to the container")

    def generate(self, video, prompt, seed, steps, wav_out):
        self.calls.append({"video": Path(video).suffix, "prompt": prompt, "seed": seed, "steps": steps})
        if self.fail_run:
            raise self.fail_run if isinstance(self.fail_run, BaseException) else RuntimeError("CUDA out of memory")
        rate, seconds = 48_000, 2
        with wave.open(str(wav_out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x10\x00\xf0\xff" * (rate * seconds // 2))


def no_fetch(base, say=print):
    return {}


def wait_for(client: TestClient, stage: str, timeout: float = 10) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.get("/health").json()["status"] == stage:
            return
        time.sleep(0.02)
    raise AssertionError(f"never reached {stage}")


@pytest.fixture
def ready():
    model = StubModel()
    model.go.set()
    app = create_app(model, Settings(), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "ready")
        yield client, model


def predict(client: TestClient, clip: bytes, fmt: str, **extra):
    inputs = {"video": base64.b64encode(clip).decode(), "format": fmt, **extra}
    return client.post("/v1/predict", json={"model": "ghcr.io/owner/hunyuan-foley@sha256:" + "0" * 64,
                                            "inputs": inputs})


def test_health_answers_while_loading_and_models_waits():
    model = StubModel()
    app = create_app(model, Settings(), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "loading")
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["status"] == "loading"
        assert client.get("/v1/models").status_code == 503  # GPM's D331 check: not yet
        assert client.post("/v1/predict", json={}).status_code == 503
        model.go.set()
        wait_for(client, "ready")
        listed = client.get("/v1/models")
        assert listed.status_code == 200
        assert listed.json()["data"] == [{"id": MODEL_ID, "object": "model", "owned_by": "tencent"}]


def test_health_after_load_mode():
    model = StubModel()
    app = create_app(model, Settings(health_after_load=True), fetch=no_fetch)
    with TestClient(app) as client:
        time.sleep(0.1)
        assert client.get("/health").status_code == 503
        model.go.set()
        deadline = time.time() + 10
        while client.get("/health").status_code != 200 and time.time() < deadline:
            time.sleep(0.02)
        assert client.get("/health").status_code == 200


def test_failed_load_is_said_on_health():
    model = StubModel(fail_load=True)
    model.go.set()
    app = create_app(model, Settings(), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "failed")
        health = client.get("/health")
        assert health.status_code == 500 and "CUDA" in health.json()["error"]
        assert client.get("/v1/models").status_code == 503


@pytest.mark.parametrize("fmt,audio_codec", [("mp4", "aac"), ("mov", "aac"), ("webm", "opus")])
def test_clip_comes_back_with_sound_video_copied(ready, tmp_path, fmt, audio_codec):
    client, model = ready
    source = make_clip(tmp_path / f"in.{fmt}", 2, fmt, with_audio=True)
    answer = predict(client, source, fmt, prompt="  rain on a tin roof ", seed=7, steps=25)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    out = base64.b64decode(body["outputs"]["video"], validate=True)
    assert body["outputs"]["seed"] == 7
    # What GPM's runner checks: the source's container by its first bytes.
    if fmt == "webm":
        assert out.startswith(b"\x1a\x45\xdf\xa3") and b"webm" in out[:64]
    else:
        assert out[4:8] == b"ftyp"
        assert (out[8:12] == b"qt  ") == (fmt == "mov")
    before, after = probe(source, tmp_path), probe(out, tmp_path)
    vin = [s for s in before["streams"] if s["codec_type"] == "video"][0]
    vout = [s for s in after["streams"] if s["codec_type"] == "video"]
    aout = [s for s in after["streams"] if s["codec_type"] == "audio"]
    assert len(vout) == 1 and vout[0]["codec_name"] == vin["codec_name"]
    assert (vout[0]["width"], vout[0]["height"]) == (vin["width"], vin["height"])
    assert len(aout) == 1  # the generated sound replaces the clip's own
    assert aout[0]["codec_name"] == audio_codec
    assert int(aout[0]["sample_rate"]) == 48_000 and aout[0]["channels"] == 2
    assert model.calls[-1] == {"video": f".{fmt}", "prompt": "rain on a tin roof", "seed": 7, "steps": 25}


def test_defaults_without_prompt_seed_steps(ready, tmp_path):
    client, model = ready
    answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4")
    assert answer.status_code == 200, answer.text
    call = model.calls[-1]
    assert call["prompt"] == "" and call["steps"] == 50 and 0 <= call["seed"] < 2**32


def test_too_long_refused(ready, tmp_path):
    client, model = ready
    answer = predict(client, make_clip(tmp_path / "in.mp4", 16, "mp4"), "mp4")
    assert answer.status_code == 400 and answer.json()["error"]["type"] == "clip_too_long"
    assert model.calls == []


def test_too_short_refused(ready, tmp_path):
    client, _ = ready
    answer = predict(client, make_clip(tmp_path / "in.mp4", 0.5, "mp4"), "mp4")
    assert answer.status_code == 400 and answer.json()["error"]["type"] == "clip_too_short"


def test_too_large_refused(tmp_path):
    model = StubModel()
    model.go.set()
    app = create_app(model, Settings(max_mb=0.001), fetch=no_fetch)  # 1000 bytes
    with TestClient(app) as client:
        wait_for(client, "ready")
        answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4")
        assert answer.status_code == 413
        assert model.calls == []


def test_wrong_container_refused(ready, tmp_path):
    client, _ = ready
    webm = make_clip(tmp_path / "in.webm", 2, "webm")
    answer = predict(client, webm, "mp4")
    assert answer.status_code == 415 and answer.json()["error"]["type"] == "wrong_format"


def test_unreadable_clip_refused(ready):
    client, _ = ready
    junk = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200
    answer = predict(client, junk, "mp4")
    assert answer.status_code == 422 and answer.json()["error"]["type"] == "unreadable_clip"


@pytest.mark.parametrize("body", [
    {"inputs": {"video": "AAAA", "format": "mp4"}},                                  # no model
    {"model": "m", "inputs": {"video": "AAAA"}},                                     # no format
    {"model": "m", "inputs": {"video": "AAAA", "format": "avi"}},                    # format not taken
    {"model": "m", "inputs": {"video": "not base64!", "format": "mp4"}},
    {"model": "m", "inputs": {"video": "AAAA", "format": "mp4", "guidance": 3}},     # not an input it takes
    {"model": "m", "inputs": {"format": "mp4"}},
])
def test_bad_requests(ready, body):
    client, _ = ready
    assert client.post("/v1/predict", json=body).status_code == 400


@pytest.mark.parametrize("field,value", [("seed", -1), ("seed", 2**63), ("seed", True), ("seed", "7"),
                                         ("steps", 0), ("steps", 101), ("steps", 50.0), ("prompt", 3),
                                         ("prompt", "x" * 4001)])
def test_bad_fields(ready, tmp_path, field, value):
    client, model = ready
    answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4", **{field: value})
    assert answer.status_code == 400, answer.text
    assert model.calls == []


def test_not_json(ready):
    client, _ = ready
    assert client.post("/v1/predict", content=b"{", headers={"content-type": "application/json"}).status_code == 400


def test_model_failure_is_a_server_error(tmp_path):
    model = StubModel(fail_run=True)
    model.go.set()
    app = create_app(model, Settings(), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "ready")
        answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4")
        # GPM's runner takes a 5xx as a lost machine and queues the job again.
        assert answer.status_code == 500 and answer.json()["error"]["type"] == "engine_failed"


def test_fifteen_seconds_taken(ready, tmp_path):
    client, model = ready
    answer = predict(client, make_clip(tmp_path / "in.mp4", 15, "mp4"), "mp4")
    assert answer.status_code == 200, answer.text


def test_the_shipped_example_is_answered(ready):
    """examples/example.json — the build's `example` (GPM D331) — passes every check the server makes."""
    client, model = ready
    example = json.loads((Path(__file__).parent.parent / "examples" / "example.json").read_text())
    answer = client.post("/v1/predict", json={"model": "m", "inputs": example})
    assert answer.status_code == 200, answer.text
    assert "outputs" in answer.json()
    assert model.calls[-1]["steps"] == 10


def test_gpm_bounds_taken(ready, tmp_path):
    """Whatever GPM's router lets through for a job is taken: seeds to 2**63-1, 1 step, 4000 characters."""
    client, model = ready
    clip = make_clip(tmp_path / "in.mp4", 2, "mp4")
    answer = predict(client, clip, "mp4", seed=2**63 - 1, steps=1, prompt="x" * 4000)
    assert answer.status_code == 200, answer.text
    assert model.calls[-1]["seed"] == 2**63 - 1 and model.calls[-1]["steps"] == 1


def test_short_video_with_long_sound_refused(ready, tmp_path):
    """The video stream's own length is measured, not the longest stream's."""
    client, model = ready
    clip = make_clip(tmp_path / "in.mp4", 0.4, "mp4", with_audio=True, audio_seconds=5)
    answer = predict(client, clip, "mp4")
    assert answer.status_code == 400 and answer.json()["error"]["type"] == "clip_too_short"
    assert model.calls == []


def test_large_frames_refused(tmp_path):
    model = StubModel()
    model.go.set()
    app = create_app(model, Settings(max_pixels=96 * 64 - 1), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "ready")
        answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4")
        assert answer.status_code == 400 and answer.json()["error"]["type"] == "frame_too_large"


@pytest.mark.parametrize("error,status,stage", [
    (ValueError("need at least one array to stack"), 422, "ready"),          # the clip's: the job fails
    (RuntimeError("CUDA out of memory. Tried to allocate"), 500, "ready"),   # the machine's: queued again
    (RuntimeError("CUDA error: device-side assert triggered"), 500, "failed"),  # the card is spoiled
])
def test_model_failures(tmp_path, error, status, stage):
    model = StubModel(fail_run=error)
    model.go.set()
    app = create_app(model, Settings(), fetch=no_fetch)
    with TestClient(app) as client:
        wait_for(client, "ready")
        answer = predict(client, make_clip(tmp_path / "in.mp4", 2, "mp4"), "mp4")
        assert answer.status_code == status, answer.text
        assert client.get("/health").json()["status"] == stage
