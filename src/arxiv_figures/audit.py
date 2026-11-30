"""Read-only collection checks and the original Parquet missing-code count."""
from contextlib import closing
import argparse
import collections
import json
import sqlite3
from pathlib import Path

from .common import inside


def audit_collection(root):
    root = Path(root).resolve()
    with closing(sqlite3.connect((root / "collection.sqlite3").as_uri() + "?mode=ro", uri=True)) as database:
        integrity = database.execute("PRAGMA quick_check").fetchone()[0]
        records = [json.loads(row[0]) for row in database.execute("SELECT record FROM images")]
        states = dict(database.execute("SELECT status, COUNT(*) FROM papers GROUP BY status"))
    pending = [r for r in records if r.get("storage_status", "local") != "archived"]
    missing = [r["image_file"] for r in pending if not inside(root, r["image_file"]).is_file()]
    return {"integrity": integrity, "total_images": len(records), "local_images": len(pending),
            "archived_images": len(records) - len(pending), "paper_states": states,
            "review_statuses": dict(collections.Counter(r.get("review_status", "unknown") for r in records)),
            "missing_local_images": missing,
            "local_image_gib": sum(inside(root, r["image_file"]).stat().st_size
                                   for r in pending if inside(root, r["image_file"]).is_file()) / 1024**3}


def count_missing_tikz(folder):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = sorted(Path(folder).glob("*.parquet"))
    if not files:
        raise ValueError("No Parquet files found")
    total = missing = 0
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["tikz_code"], batch_size=1024):
            code = batch.column(0)
            blank = pc.equal(pc.utf8_trim_whitespace(pc.fill_null(code, "")), "")
            total += batch.num_rows
            missing += pc.sum(pc.cast(blank, "int64")).as_py() or 0
    return {"files": len(files), "records": total, "missing_tikz": missing,
            "definition": "null, empty, or whitespace-only TikZ; does not validate images or compilation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collection").add_argument("root", type=Path)
    sub.add_parser("parquet").add_argument("folder", type=Path)
    args = parser.parse_args()
    result = audit_collection(args.root) if args.command == "collection" else count_missing_tikz(args.folder)
    print(json.dumps(result, indent=2))
