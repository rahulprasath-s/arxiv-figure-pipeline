"""Record verified remote locations before deleting explicitly approved local copies."""
from contextlib import closing
import argparse
import datetime as dt
import json
import shutil
import sqlite3
from pathlib import Path

from .collector import export_manifest
from .common import inside, inventory, read_records, sha256, write_json
from .upload import batch_config
from .verify import receipt_path


def validate_files(stage, verification, allow_missing=False):
    expected = {entry["path"]: entry for entry in verification["files"]}
    if len(expected) != verification["file_count"]:
        raise ValueError("Invalid verification receipt")
    if any(path.is_symlink() for path in stage.rglob("*")):
        raise ValueError("Refusing staging symlinks")
    actual = {path.relative_to(stage).as_posix(): path for path in inventory(stage)}
    if set(actual) - set(expected) or (not allow_missing and set(actual) != set(expected)):
        raise ValueError("Staging inventory changed after remote verification")
    for name, path in actual.items():
        if path.stat().st_size != expected[name]["size"] or sha256(path) != expected[name]["sha256"]:
            raise ValueError(f"Staged file changed after verification: {name}")
    return expected


def cleanup(root, stage, archive, receipt):
    verification = json.loads((archive / "verification.json").read_text())
    expected = validate_files(stage, verification, allow_missing=True)
    records = read_records(archive / "images.jsonl")
    paths = []
    for record in records:
        original = inside(root, record["local_image_file"])
        if original.parent != root / "images" or original.is_symlink():
            raise ValueError("Refusing unexpected original image location")
        if original.exists() and sha256(original) != expected[record["image_file"]]["sha256"]:
            raise ValueError("Original image changed after verification")
        paths.append(original)
    for path in paths:
        path.unlink(missing_ok=True)
    if stage.exists():
        shutil.rmtree(stage)
    receipt["local_cleanup_status"] = "complete"
    write_json(archive / "archive_receipt.json", receipt)
    return receipt


def archive_batch(root, stage, confirm_delete=False):
    if not confirm_delete:
        raise ValueError("Deletion requires explicit --confirm-delete")
    root, stage = Path(root).resolve(), Path(stage).resolve()
    if root.is_relative_to(stage) or stage.is_relative_to(root):
        raise ValueError("Collection and staging folders must not overlap")
    # Resume a cleanup interrupted after its durable archive checkpoint.
    for path in (root / "archives").glob("batch-*/archive_receipt.json"):
        previous = json.loads(path.read_text())
        if previous.get("staging_path") == str(stage):
            if previous["local_cleanup_status"] == "complete":
                return previous
            return cleanup(root, stage, path.parent, previous)
    stage, repo, prefix = batch_config(stage)
    verification = json.loads(receipt_path(stage).read_text())
    if (verification["repo_id"] != repo or verification["path_in_repo"] != prefix
            or not verification["private"]):
        raise ValueError("Verification receipt does not match private batch")
    expected_files = validate_files(stage, verification)
    summary = json.loads((stage / "batch_summary.json").read_text())
    batch = summary["batch_id"]
    records = read_records(stage / "images.jsonl")
    if not records or len(records) != summary["candidate_images"]:
        raise ValueError("Incorrect staged image count")
    if len({r["local_image_file"] for r in records}) != len(records):
        raise ValueError("Duplicate local image paths")
    for item in json.loads((stage / "support_file_map.json").read_text()):
        if not inside(root, item["local_path"]).is_file():
            raise ValueError("Original screening/discovery metadata is missing")
    destination = root / "archives" / batch
    if destination.exists():
        raise FileExistsError("Archive directory already exists without a usable receipt")
    with closing(sqlite3.connect(root / "collection.sqlite3")) as database, database:
        if database.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Database integrity failed")
        saved = {json.loads(row[1])["image_file"]: (row[0], json.loads(row[1]))
                 for row in database.execute("SELECT hash, record FROM images")}
        for record in records:
            original = inside(root, record["local_image_file"])
            current = saved.get(record["local_image_file"])
            if (not current or current[1].get("storage_status", "local") == "archived"
                    or original.parent != root / "images" or original.is_symlink()
                    or original.stem != current[0] or not original.is_file()):
                raise ValueError("Image is missing, changed, or already archived")
            expected = expected_files[record["image_file"]]
            if sha256(original) != expected["sha256"]:
                raise ValueError("Original does not match verified upload")
        backup = root / f"collection.before-{batch}-archive.sqlite3"
        if backup.exists():
            raise FileExistsError("Archive backup already exists; inspect prior attempt")
        with closing(sqlite3.connect(backup)) as snapshot:
            database.backup(snapshot)
        destination.mkdir(parents=True)
        for name in ["images.jsonl", "batch_summary.json", "README.md", "support_file_map.json"]:
            shutil.copy2(stage / name, destination / name)
        shutil.copy2(receipt_path(stage), destination / "verification.json")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        database.execute("CREATE TABLE IF NOT EXISTS archived_batches (batch_id TEXT PRIMARY KEY, repo_id TEXT, revision TEXT, image_count INTEGER, archived_at TEXT)")
        for record in records:
            digest, updated = saved[record["local_image_file"]]
            updated["storage_status"] = "archived"
            updated["archive"] = {"batch_id": batch, "repo_id": repo, "repo_type": "dataset",
                                  "revision": verification["revision"],
                                  "path_in_repo": f'{prefix}/{record["image_file"]}'}
            database.execute("UPDATE images SET record=? WHERE hash=?", (json.dumps(updated), digest))
        database.execute("INSERT INTO archived_batches VALUES (?,?,?,?,?)",
                         (batch, repo, verification["revision"], len(records), now))
        database.commit()
        receipt = {"batch_id": batch, "repo_id": repo, "revision": verification["revision"],
                   "path_in_repo": prefix, "image_count": len(records), "archived_at": now,
                   "staging_path": str(stage), "local_cleanup_status": "pending"}
        write_json(destination / "archive_receipt.json", receipt)
        export_manifest(database, root)
    return cleanup(root, stage, destination, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--confirm-delete", action="store_true")
    args = parser.parse_args()
    print(json.dumps(archive_batch(args.root, args.stage, args.confirm_delete), indent=2))
