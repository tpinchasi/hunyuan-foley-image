#!/bin/sh
# Writes examples/example.json: the `inputs` of one predict request for the build's `example` (GPM
# D331) — a 2 s, 96x64 test pattern as MP4 (FFmpeg's own MPEG-4 encoder, no x264), well under GPM's
# 64 KB bound for an example. A rented machine is ready only once it has answered this, so its
# first answer proves the card, the weights and the muxer, at the cost of one short run (~10 s).
set -eu
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
ffmpeg -nostdin -loglevel error -y -f lavfi -i "testsrc=size=96x64:rate=25:duration=2" \
  -c:v mpeg4 -q:v 10 -f mp4 "$tmp/clip.mp4"
python3 - "$tmp/clip.mp4" <<'PY'
import base64, json, sys
clip = open(sys.argv[1], "rb").read()
example = {"video": base64.b64encode(clip).decode(), "format": "mp4", "prompt": "a soft click", "seed": 1, "steps": 10}
text = json.dumps(example, separators=(",", ":"))
assert len(text) <= 64 * 1024, len(text)
open("example.json", "w").write(text + "\n")
print(f"examples/example.json: {len(text)} bytes (clip {len(clip)} bytes)")
PY
