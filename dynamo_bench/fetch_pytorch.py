"""Sparse, shallow checkout of pytorch at the installed nightly's commit.

Only benchmarks/dynamo and .ci/docker/ci_commit_pins are checked out, into
.cache/pytorch/<commit>. Prints the path and the transformers pin found there.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "pytorch"
REPO = "https://github.com/pytorch/pytorch.git"
SPARSE = ["benchmarks/dynamo", ".ci/docker/ci_commit_pins"]


def torch_commit() -> str:
    import torch

    return torch.version.git_version


def checkout_dir(commit: str) -> pathlib.Path:
    return CACHE / commit


def git(*args: str, cwd: pathlib.Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def fetch(commit: str) -> pathlib.Path:
    d = checkout_dir(commit)
    marker = d / ".done"
    if marker.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    git("init", "-q", cwd=d)
    subprocess.run(["git", "remote", "remove", "origin"], cwd=d, capture_output=True)
    git("remote", "add", "origin", REPO, cwd=d)
    git("sparse-checkout", "set", "--no-cone", *[f"/{p}/" for p in SPARSE], cwd=d)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=d)
    git("checkout", "-q", "FETCH_HEAD", cwd=d)
    marker.write_text(commit + "\n")
    return d


def transformers_pin(d: pathlib.Path) -> str | None:
    req = d / ".ci" / "docker" / "ci_commit_pins" / "huggingface-requirements.txt"
    if not req.exists():
        return None
    for line in req.read_text().splitlines():
        line = line.strip()
        if line.startswith("transformers=="):
            return line.split("==", 1)[1]
    return None


def main() -> None:
    commit = torch_commit()
    d = fetch(commit)
    pin = transformers_pin(d)
    print(f"pytorch {commit[:11]} -> {d}")
    print(f"transformers pin: {pin}")
    if not (d / "benchmarks" / "dynamo" / "huggingface.py").exists():
        sys.exit("benchmarks/dynamo/huggingface.py missing from checkout")


if __name__ == "__main__":
    main()
