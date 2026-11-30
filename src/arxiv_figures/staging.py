"""Snapshot pending images with hard links and shard every large directory."""
from contextlib import closing
import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

from .common import inside, inventory, sha256, write_json, write_records


def prepare(root, output, batch, repo):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not re.fullmatch(r"batch-\d{3,}", batch):
        raise ValueError("Batch must look like batch-004")
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Staging and collection must be separate, non-overlapping folders")
    if output.exists():
        raise FileExistsError("Use a new staging directory; existing upload snapshots are immutable")
    database_path = root / "collection.sqlite3"
    with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as database:
        if database.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Database integrity check failed")
        records = [json.loads(row[0]) for row in database.execute("SELECT record FROM images ORDER BY rowid")]
        pending = [r for r in records if r.get("storage_status", "local") != "archived"]
        if not pending:
            raise ValueError("No local images to upload")
        for record in pending:
            original = inside(root, record["image_file"])
            if original.parent != root / "images" or original.is_symlink() or not original.is_file():
                raise ValueError(f"Invalid or missing original image: {original}")
            if not re.fullmatch(r"[0-9a-f]{64}\.png", original.name):
                raise ValueError("Expected a pixel-hash PNG filename")
        (output / "images").mkdir(parents=True)
        (output / "checkpoints").mkdir()
        with closing(sqlite3.connect(output / "checkpoints/collection.sqlite3")) as snapshot:
            database.backup(snapshot)
    remote_records = []
    for record in pending:
        original = inside(root, record["image_file"])
        relative = Path("images") / original.name[:2] / original.name
        destination = output / relative
        destination.parent.mkdir(exist_ok=True)
        os.link(original, destination)  # Same filesystem required; never fall back to copying GBs.
        remote_records.append({**record, "local_image_file": record["image_file"],
                               "image_file": relative.as_posix(), "batch_id": batch})
    write_records(output / "images.jsonl", remote_records)
    write_records(output / "images/metadata.jsonl", [
        {**r, "file_name": Path(r["image_file"]).relative_to("images").as_posix()}
        for r in remote_records])
    write_records(output / "checkpoints/original_images.jsonl", records)
    write_records(output / "checkpoints/original_pending_images.jsonl", pending)
    support = []
    for folder in ["reports", "metadata"]:
        for source in sorted((root / folder).rglob("*.json")):
            original_relative = source.relative_to(root).as_posix()
            if source.is_symlink():
                raise ValueError("Source metadata symlinks are not supported")
            shard = hashlib.sha256(original_relative.encode()).hexdigest()[:2]
            remote = Path(folder) / shard / source.relative_to(root / folder)
            destination = output / remote
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            support.append({"local_path": original_relative, "remote_path": remote.as_posix(),
                            "sha256": sha256(destination)})
    write_json(output / "support_file_map.json", support)
    prefix = f"batches/{batch}"
    write_json(output / "batch_summary.json", {
        "batch_id": batch, "repo_id": repo, "path_in_repo": prefix,
        "candidate_images": len(pending), "collection_complete": False,
        "collected_submission_min": min(r.get("submitted", "") for r in pending),
        "collected_submission_max": max(r.get("submitted", "") for r in pending),
        "images": [{"path": r["image_file"], "size": (output / r["image_file"]).stat().st_size}
                   for r in remote_records],
    })
    (output / "README.md").write_text(
        f"---\npretty_name: arXiv Figure Candidates - {batch}\n---\n"
        f"# {batch}\n\n{len(pending):,} pending candidate assets, not all visually reviewed. "
        "No TikZ indicators found in scanned v1 sources is not proof that TikZ never existed. "
        "Source licenses are unverified; no blanket redistribution license is assigned.\n\n"
        "Image paths are relative to this batch directory. `images/metadata.jsonl` supports "
        "ImageFolder loading; `images.jsonl` preserves local/remote path mappings. "
        "`support_file_map.json` maps sharded screening/discovery files to their original "
        "local paths. `checkpoints/` preserves SQLite and original manifests for resuming.\n",
        encoding="utf-8")
    counts = {}
    for path in inventory(output):
        counts[path.parent] = counts.get(path.parent, 0) + 1
    if max(counts.values()) >= 10000:
        raise ValueError("A staging folder still contains too many entries")
    return {"stage": str(output), "images": len(pending), "files": sum(counts.values()), "prefix": prefix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output, args.batch, args.repo), indent=2))
