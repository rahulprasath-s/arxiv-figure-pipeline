import argparse
import hashlib
import json
import os
import re
from pathlib import Path

_V_RE = re.compile(r"^v(\d+)$")

def hash_code(code):
    if not isinstance(code, str):
        code = "" if code is None else str(code)
    return hashlib.sha256(code.encode("utf-8")).hexdigest()

def version_rank(tikz_version):
    if not isinstance(tikz_version, str):
        return -1
    if tikz_version == "final_version":
        return 10**12
    m = _V_RE.fullmatch(tikz_version.strip())
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return -1
    return -1

def safe_mkdir(p):
    p.mkdir(parents=True, exist_ok=True)

def load_json_list(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        return []
    except Exception:
        return []

def atomic_write_json(path, obj):
    safe_mkdir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def record_sort_key(rec):
    return (
        version_rank(rec.get("tikz_version", "")),
        int(rec.get("source_doc_idx", -1)) if rec.get("source_doc_idx", None) is not None else -1,
        int(rec.get("source_fig_idx", -1)) if rec.get("source_fig_idx", None) is not None else -1,
        str(rec.get("file_id", "")))

def dedup_one_paper(entries):
    best_by_hash = {}
    for e in entries:
        code = e.get("code", "")
        h = hash_code(code)
        cur = best_by_hash.get(h)
        if cur is None:
            best_by_hash[h] = e
            continue
        r_new = version_rank(e.get("tikz_version", ""))
        r_cur = version_rank(cur.get("tikz_version", ""))
        if r_new > r_cur:
            best_by_hash[h] = e
        elif r_new == r_cur:
            fid_new = str(e.get("file_id", ""))
            fid_cur = str(cur.get("file_id", ""))
            if fid_new > fid_cur:
                best_by_hash[h] = e
    deduped = list(best_by_hash.values())
    deduped.sort(key=record_sort_key)
    return deduped

def iter_paper_jsons(dir_path):
    if not dir_path.exists():
        return []
    return sorted(dir_path.glob("*.json"))

def argparse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffs_processed", required=True, help="Path to diffs_processed directory (contains <arxiv_id>.json).")
    parser.add_argument("--diffs_new_processed", required=True, help="Path to diffs_new_processed directory (contains <arxiv_id>.json).")
    parser.add_argument("--output_dir", required=True, help="Output directory, e.g. diffs_deduplicated")
    parser.add_argument("--batch_size", type=int, default=5000, help="Number of samples per output JSON.")
    parser.add_argument("--output_prefix", default="arxiv_diff_", help="Output file prefix (default arxiv_diff_)")
    args = parser.parse_args()
    return args

def main():
    args = argparse_args()
    diffs_processed = Path(args.diffs_processed)
    diffs_new_processed = Path(args.diffs_new_processed)
    out_dir = Path(args.output_dir)
    safe_mkdir(out_dir)
    all_out_samples = []
    def process_dir(in_dir, drop_final_version, tag):
        files = iter_paper_jsons(in_dir)
        ok = 0
        empty = 0
        total_in = 0
        total_out = 0
        print(f"[INFO] Scanning {tag}: {len(files)} files in {in_dir}")
        for p in files:
            entries = load_json_list(p)
            if not entries:
                empty += 1
                continue
            total_in += len(entries)
            if drop_final_version:
                entries = [e for e in entries if e.get("tikz_version") != "final_version"]
            if not entries:
                empty += 1
                continue
            deduped = dedup_one_paper(entries)
            total_out += len(deduped)
            all_out_samples.extend(deduped)
            ok += 1
        print(f"[INFO] {tag}: ok_files={ok}, empty_or_skipped={empty}, total_in={total_in}, total_out={total_out}")
        return ok, empty, total_out
    process_dir(diffs_processed, drop_final_version=True, tag="diffs_processed (drop final_version)")
    process_dir(diffs_new_processed, drop_final_version=False, tag="diffs_new_processed (keep final_version)")
    all_out_samples.sort(key=lambda r: (
        str(r.get("versioned_id", "")),
        version_rank(r.get("tikz_version", "")),
        int(r.get("source_doc_idx", -1)) if r.get("source_doc_idx", None) is not None else -1,
        int(r.get("source_fig_idx", -1)) if r.get("source_fig_idx", None) is not None else -1,
        str(r.get("file_id", ""))))
    bs = max(1, int(args.batch_size))
    num_written = 0
    batch_idx = 0
    cur = []
    for rec in all_out_samples:
        cur.append(rec)
        if len(cur) >= bs:
            out_path = out_dir / f"{args.output_prefix}{batch_idx}.json"
            atomic_write_json(out_path, cur)
            num_written += len(cur)
            batch_idx += 1
            cur = []
    if cur:
        out_path = out_dir / f"{args.output_prefix}{batch_idx}.json"
        atomic_write_json(out_path, cur)
        num_written += len(cur)
    summary = {
        "diffs_processed": str(diffs_processed),
        "diffs_new_processed": str(diffs_new_processed),
        "output_dir": str(out_dir),
        "batch_size": bs,
        "num_output_files": batch_idx + (1 if cur else 0),
        "num_samples_written": num_written,
        "notes": [
            "Dedup is exact within each <arxiv_id>.json only (sha256(code)).",
            "When duplicates exist, keeps later tikz_version (v1 < v2 < ... < final_version).",
            "Drops tikz_version=final_version from diffs_processed, but keeps it from diffs_new_processed."]}
    atomic_write_json(out_dir / "summary.json", summary)
    print("\n=== DONE ===")
    print(f"[INFO] Total samples written: {num_written}")
    print(f"[INFO] Output batches: {summary['num_output_files']}")
    print(f"[INFO] Summary: {out_dir / 'summary.json'}")

if __name__ == "__main__":
    main()