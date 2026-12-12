"""The clip in and the clip out: told by its first bytes, measured with ffprobe, and the sound put
in with ffmpeg — the video stream copied, never re-encoded, as Tencent's `merge_audio_video` does.

Every clip is someone else's bytes. It is only ever decoded inside the container: by ffprobe and
ffmpeg here, each with a time limit and reading local files only (`-protocol_whitelist file`, so a
clip cannot make them open a URL), and by PyAV in Tencent's frame reader, which has no timer of its
own — it is bounded by the clip's length, frame size and frame rate, checked here first, and by
GPM's run limit for the job.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

#: The containers GPM sends (D355) and the audio codec each takes: AAC in MP4 and MOV, as Tencent's
#: muxer writes; Opus in WebM, the codec WebM allows that matches 48 kHz.
FORMATS = {
    "mp4": {"muxer": "mp4", "audio": ["-c:a", "aac"], "extra": ["-movflags", "+faststart"]},
    "mov": {"muxer": "mov", "audio": ["-c:a", "aac"], "extra": ["-movflags", "+faststart"]},
    "webm": {"muxer": "webm", "audio": ["-c:a", "libopus"], "extra": []},
}
EBML = b"\x1a\x45\xdf\xa3"
PROBE_TIMEOUT_S = 30
MUX_TIMEOUT_S = 120


class MediaError(ValueError):
    """The clip is not what it says, or cannot be read: the caller's input, answered 4xx."""


def matches_format(data: bytes, fmt: str) -> bool:
    """Whether the bytes start as their stated container does — the same test GPM's job runner
    applies to the clip that comes back (`ftyp` at the fifth byte for ISO base media; an EBML
    header naming `webm` for WebM)."""
    if fmt in ("mp4", "mov"):
        return len(data) >= 12 and data[4:8] == b"ftyp"
    if fmt == "webm":
        return data.startswith(EBML) and b"webm" in data[:64]
    return False


@dataclass(frozen=True)
class Probe:
    seconds: float  # the video stream's own length (not the longest stream's)
    start: float    # when the video stream starts
    width: int
    height: int
    fps: float


def _number(value: object) -> Optional[float]:
    try:
        n = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return n if n == n and n not in (float("inf"), float("-inf")) else None


def _rate(value: object) -> Optional[float]:
    if isinstance(value, str) and "/" in value:
        num, _, den = value.partition("/")
        n, d = _number(num), _number(den)
        return n / d if n is not None and d else None
    return _number(value)


def _clock(value: object) -> Optional[float]:
    """Matroska's DURATION tag, `HH:MM:SS.nnnnnnnnn`."""
    if not isinstance(value, str) or value.count(":") != 2:
        return None
    h, m, sec = value.split(":")
    parts = [_number(h), _number(m), _number(sec)]
    return None if None in parts else parts[0] * 3600 + parts[1] * 60 + parts[2]  # type: ignore[operator]


def probe(path: Path) -> Probe:
    """The clip's first video stream, by its container: its length, start, frame size and rate.
    MediaError where it has none or ffprobe cannot read it."""
    try:
        done = subprocess.run(
            ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
             "-show_entries",
             "format=duration:stream=codec_type,duration,start_time,width,height,avg_frame_rate,r_frame_rate"
             ":stream_tags=DURATION",
             "-of", "json", str(path)],
            capture_output=True, timeout=PROBE_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("the clip could not be read in time") from exc
    if done.returncode != 0:
        raise MediaError("the clip could not be read: " + done.stderr.decode(errors="replace").strip()[:300])
    try:
        info = json.loads(done.stdout)
    except ValueError as exc:
        raise MediaError("the clip could not be read") from exc
    if not isinstance(info, dict):
        raise MediaError("the clip could not be read")
    videos = [s for s in (info.get("streams") or []) if isinstance(s, dict) and s.get("codec_type") == "video"]
    if not videos:
        raise MediaError("the clip has no video stream")
    v = videos[0]
    seconds = (_number(v.get("duration")) or _clock((v.get("tags") or {}).get("DURATION"))
               or _number((info.get("format") or {}).get("duration")))
    width, height = _number(v.get("width")), _number(v.get("height"))
    if seconds is None or not width or not height:
        raise MediaError("the clip's length or frame size could not be read")
    fps = _rate(v.get("avg_frame_rate")) or _rate(v.get("r_frame_rate")) or 0.0
    return Probe(seconds=seconds, start=_number(v.get("start_time")) or 0.0,
                 width=int(width), height=int(height), fps=fps)


def mux(video: Path, audio_wav: Path, out: Path, fmt: str) -> None:
    """The source clip's first video stream, copied, with the generated sound in place of any it
    had, in the source's own container. The audio settings are Tencent's (`media_utils.py`):
    two channels, the first channel in both, 192 kb/s; 48 kHz as the model makes it."""
    spec = FORMATS[fmt]
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-protocol_whitelist", "file", "-i", str(video),
        "-protocol_whitelist", "file", "-i", str(audio_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        *spec["audio"], "-ac", "2", "-af", "pan=stereo|c0=c0|c1=c0", "-ar", "48000", "-b:a", "192k",
        *spec["extra"],
        "-f", spec["muxer"], str(out),
    ]
    try:
        done = subprocess.run(command, capture_output=True, timeout=MUX_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("putting the sound in the clip took too long") from exc
    if done.returncode != 0:
        raise MediaError("the sound could not be put in the clip: "
                         + done.stderr.decode(errors="replace").strip()[:300])
