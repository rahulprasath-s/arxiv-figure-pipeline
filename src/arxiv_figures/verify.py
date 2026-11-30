"""Verify every staged file against an immutable Hugging Face commit."""
import argparse
import datetime as dt
import hashlib
import re
from pathlib import Path

from .common import inventory, write_json
from .upload import batch_config


def receipt_path(stage):
    stage = Path(stage)
    return stage.with_name(stage.name + ".verified.json")


def verify(stage, revision, repo=None, api=None):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use the full 40-character immutable commit SHA")
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    stage, repo, prefix = batch_config(stage, repo)
    receipt = receipt_path(stage)
    # A failed re-verification must not leave an earlier success receipt usable.
    if receipt.exists():
        receipt.unlink()
    if not api.dataset_info(repo).private:
        raise ValueError("Repository is not private")
    remote = {entry.path: entry for entry in api.list_repo_tree(
        repo, repo_type="dataset", revision=revision, path_in_repo=prefix, recursive=True)
        if hasattr(entry, "size")}
    files, checked = inventory(stage), []
    if not files:
        raise ValueError("No staged files")
    for number, path in enumerate(files, 1):
        if path.is_symlink():
            raise ValueError("Staging symlinks are not allowed")
        relative = path.relative_to(stage).as_posix()
        entry = remote.get(f"{prefix}/{relative}")
        size = path.stat().st_size
        if entry is None or entry.size != size:
            raise ValueError(f"Missing or wrong-sized remote file: {relative}")
        sha256, git = hashlib.sha256(), hashlib.sha1()
        git.update(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(chunk)
                git.update(chunk)
        lfs = getattr(entry, "lfs", None)
        expected = (lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256) if lfs else entry.blob_id
        actual = sha256.hexdigest() if lfs else git.hexdigest()
        if actual != expected:
            raise ValueError(f"Remote hash mismatch: {relative}")
        checked.append({"path": relative, "size": size, "sha256": sha256.hexdigest()})
        if number % 1000 == 0:
            print(f"Verified {number}/{len(files)} files", flush=True)
    result = {"repo_id": repo, "revision": revision, "path_in_repo": prefix,
              "verified_at": dt.datetime.now(dt.timezone.utc).isoformat(),
              "private": True, "files": checked, "file_count": len(checked)}
    write_json(receipt, result)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repo")
    args = parser.parse_args()
    print("Verified receipt:", verify(args.stage, args.revision, args.repo))
