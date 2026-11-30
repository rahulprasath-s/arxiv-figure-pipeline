"""List cached sources for completed papers; deletion is explicitly opt-in."""
from contextlib import closing
import argparse
import json
import sqlite3
from pathlib import Path


def cleanup_sources(root, delete=False):
    root = Path(root).resolve()
    with closing(sqlite3.connect((root / "collection.sqlite3").as_uri() + "?mode=ro", uri=True)) as database:
        if database.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Database integrity check failed")
        completed = {row[0] for row in database.execute("SELECT id FROM papers WHERE status='complete'")}
    paths = [path for path in (root / "sources").glob("*.source")
             if path.stem in completed and not path.is_symlink()]
    result = {"delete_requested": delete, "files": len(paths),
              "bytes": sum(path.stat().st_size for path in paths),
              "paths": [str(path) for path in paths]}
    if delete:
        for path in paths:
            path.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    print(json.dumps(cleanup_sources(args.root, args.delete), indent=2))
