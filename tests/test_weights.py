"""The weights check, on small made-up files: no network, no hub."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from foley_server import pins, weights
from foley_server.pins import HubFile, HubRepo


def small_repo(tmp_path: Path, content: bytes) -> HubRepo:
    return HubRepo("owner/thing", "a" * 40,
                   (HubFile("model.pth", len(content), hashlib.sha256(content).hexdigest()),
                    HubFile("config.json", 2)))


def lay_out(tmp_path: Path, repo: HubRepo, files: dict[str, bytes]) -> None:
    where = weights.repo_dir(tmp_path, repo)
    where.mkdir(parents=True)
    for name, data in files.items():
        (where / name).write_bytes(data)


def test_verify_accepts_the_pinned_bytes(tmp_path):
    repo = small_repo(tmp_path, b"weights")
    lay_out(tmp_path, repo, {"model.pth": b"weights", "config.json": b"{}"})
    weights.verify(tmp_path, repo)


@pytest.mark.parametrize("files,said", [
    ({"model.pth": b"weightz", "config.json": b"{}"}, "SHA-256"),
    ({"model.pth": b"weights!", "config.json": b"{}"}, "bytes"),
    ({"config.json": b"{}"}, "missing"),
])
def test_verify_refuses_anything_else(tmp_path, files, said):
    repo = small_repo(tmp_path, b"weights")
    lay_out(tmp_path, repo, files)
    with pytest.raises(weights.WeightsError, match=said):
        weights.verify(tmp_path, repo)


def test_a_verified_repository_is_not_fetched_again(tmp_path):
    repo = small_repo(tmp_path, b"weights")
    lay_out(tmp_path, repo, {"model.pth": b"weights", "config.json": b"{}"})
    (weights.repo_dir(tmp_path, repo) / weights.VERIFIED_MARKER).write_text(repo.revision + "\n")
    assert weights.fetch(tmp_path, repo) == weights.repo_dir(tmp_path, repo)  # no hub import, no network


def test_every_pin_is_a_full_commit_and_every_large_file_hashed():
    for repo in pins.ALL_REPOS:
        assert len(repo.revision) == 40 and all(c in "0123456789abcdef" for c in repo.revision)
        for f in repo.files:
            if f.size > 10_000_000 or f.name.endswith((".pth", ".bin", ".safetensors")):
                assert f.sha256 is not None and len(f.sha256) == 64, f.name
    assert len(pins.TENCENT_COMMIT) == 40
    # The download the README states: about 15.1 GB.
    assert 15.0e9 < sum(r.size for r in pins.ALL_REPOS) < 15.2e9
