"""Fetch the pinned weights into the container, then check every large file's SHA-256.

Runs once when the container starts. Nothing is loaded until every file of every repository is
the one pinned (`pins.py`): the Tencent weights are pickles, which run code when PyTorch loads them,
and a pinned commit only names the files — the hash is what proves the bytes. All three
repositories are public; no token is sent (`token=False`), so none is needed or read.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Callable

from .pins import ALL_REPOS, HubRepo

#: Where the weights land inside the container. A rented machine's container disk must hold them
#: beside the image (README, "Disk").
DEFAULT_WEIGHTS_DIR = "/opt/foley/weights"
VERIFIED_MARKER = ".verified"


class WeightsError(RuntimeError):
    pass


def repo_dir(base: Path, repo: HubRepo) -> Path:
    return base / repo.repo_id.replace("/", "--") / repo.revision


def sha256_of(path: Path, chunk: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify(base: Path, repo: HubRepo) -> None:
    """Every pinned file there, of its size, and of its SHA-256 where the hub lists one."""
    where = repo_dir(base, repo)
    for f in repo.files:
        path = where / f.name
        if not path.is_file():
            raise WeightsError(f"{repo.repo_id}@{repo.revision[:12]}: {f.name} is missing")
        size = path.stat().st_size
        if size != f.size:
            raise WeightsError(f"{repo.repo_id}@{repo.revision[:12]}: {f.name} is {size} bytes, pinned {f.size}")
        if f.sha256 is not None:
            found = sha256_of(path)
            if found != f.sha256:
                raise WeightsError(f"{repo.repo_id}@{repo.revision[:12]}: {f.name} has SHA-256 {found}, "
                                   f"pinned {f.sha256}")


def fetch(base: Path, repo: HubRepo, attempts: int = 3, say: Callable[[str], None] = print) -> Path:
    """The repository's pinned files under `base`, fetched where not already there and verified."""
    where = repo_dir(base, repo)
    marker = where / VERIFIED_MARKER
    if marker.is_file() and marker.read_text().strip() == repo.revision:
        return where
    from huggingface_hub import snapshot_download  # imported here: the smoke test runs without it

    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            say(f"fetching {repo.repo_id}@{repo.revision[:12]} ({repo.size / 1e9:.2f} GB), attempt {attempt}")
            snapshot_download(
                repo_id=repo.repo_id,
                revision=repo.revision,
                allow_patterns=[f.name for f in repo.files],
                local_dir=str(where),
                token=False,
            )
            verify(base, repo)
            marker.write_text(repo.revision + "\n")
            say(f"{repo.repo_id}@{repo.revision[:12]} verified")
            return where
        except WeightsError:
            raise  # wrong bytes at a pinned commit: fetching again will not mend it
        except Exception as exc:  # noqa: BLE001 — a network error is retried, then said
            last = exc
            time.sleep(min(60, 10 * attempt))
    raise WeightsError(f"{repo.repo_id}@{repo.revision[:12]} could not be fetched: {last!r}")


def fetch_all(base: str | None = None, say: Callable[[str], None] = print) -> dict[str, Path]:
    root = Path(base or os.environ.get("FOLEY_WEIGHTS_DIR") or DEFAULT_WEIGHTS_DIR)
    root.mkdir(parents=True, exist_ok=True)
    return {repo.repo_id: fetch(root, repo, say=say) for repo in ALL_REPOS}
