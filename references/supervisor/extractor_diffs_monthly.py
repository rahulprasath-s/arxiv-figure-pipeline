import os
import io
import re
import tarfile
import gzip
import time
import tempfile
import subprocess
import json
import requests
import unicodedata
import datetime
import random
import argparse
import hashlib
import threading

from datetime import time as dtime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from lxml import etree
from tqdm import tqdm
from subprocess import DEVNULL
from tempfile import NamedTemporaryFile

REQUEST_TIMEOUT = 30
LATEXPAND_TIMEOUT = 30
MAX_FAILURES = 3

OAI_REQUEST_TIMEOUT = 180
OAI_MAX_RETRIES = 8

TEX_KEYWORDS = [b"tikzpicture", b"circuitikz", b"tikzcd"]

ARXIV_ABS_URL = "https://arxiv.org/abs/"
ARXIV_EPRINT_URL = "https://arxiv.org/e-print/"
# OAI_URL = "https://oaipmh.arxiv.org/oai"
# OAI_URLS = [
#     "https://oaipmh.arxiv.org/oai",
#     "https://export.arxiv.org/oai2",
# ]
OAI_URLS = [
    "http://export.arxiv.org/oai2",
    "https://oaipmh.arxiv.org/oai",
]

NAMESPACES = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "arxiv": "http://arxiv.org/OAI/arXiv/",
}

LICENSE_CACHE_DEFAULT = "datikz/diffs_test/license_cache.json"

def argparse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start_date", default="2025-07-01", help="YYYY-MM-DD (UTC). OAI created-date start.")
    p.add_argument("--end_date", default="", help="YYYY-MM-DD (UTC). Default: today UTC.")
    p.add_argument("--root_dir", default="datikz", help="Root directory (default: datikz).")
    p.add_argument("--oai_state_dir", default="", help="Where to store OAI resumption tokens (default: <root_dir>/oai).")
    p.add_argument("--version_cache", default="datikz/diffs_test/version_cache.json", help="Cache file for max version per paper.")
    p.add_argument("--resume", action="store_true", help="Skip outputs that already exist.")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--num_workers", type=int, default=2, help="Parallel workers for downloads/extraction.")
    p.add_argument("--throttle", type=float, default=1.0, help="Seconds to sleep per HTTP request (+ jitter).")
    p.add_argument("--max_inflight", type=int, default=0, help="Limit inflight futures (default: 20*num_workers).")
    p.add_argument("--require_final_tikz", action="store_true", help="Only download earlier versions if FINAL version has TikZ keywords. (Default: True)")
    p.add_argument("--no-require-final-tikz", dest="require_final_tikz", action="store_false")
    p.add_argument("--sleep_between_months", type=float, default=300.0, help="Seconds to sleep between months (default: 300).")
    p.add_argument("--state_dir", default="", help="State dir for resume (default: <root_dir>/diffs_test/state).")
    p.add_argument("--save_state_every", type=int, default=100, help="Checkpoint every N processed papers.")
    p.add_argument("--license_cache", default=LICENSE_CACHE_DEFAULT, help="Cache file for arXiv license URLs.")
    p.set_defaults(resume=True)
    p.set_defaults(require_final_tikz=True)
    return p.parse_args()

def classify_license(license_url):
    if not license_url:
        return "restricted_or_unknown"
    url = license_url.lower()
    if "creativecommons.org" in url:
        return "redistributable"
    if "publicdomain/zero/1.0" in url or "cc0" in url:
        return "redistributable"
    if "arxiv.org/licenses/nonexclusive-distrib" in url:
        return "restricted_or_unknown"
    return "restricted_or_unknown"

def extract_license_from_html(html):
    m = re.search(r'https?://creativecommons\.org/[^\s"\'<>]+', html)
    if m:
        return m.group(0)
    m = re.search(r'https?://arxiv\.org/licenses/[^\s"\'<>]+', html)
    if m:
        return m.group(0)
    m = re.search(r'href=[\'"](/licenses/[^\'"]+)[\'"]', html)
    if m:
        return "https://arxiv.org" + m.group(1)
    return None

def fetch_license_abs(session, base_id, throttle_s, license_cache, cache_lock):
    with cache_lock:
        if base_id in license_cache:
            return license_cache[base_id]
    url = f"{ARXIV_ABS_URL}{base_id}"
    resp = request_with_retries(session, url, throttle_s=throttle_s)
    if resp is None or resp.status_code != 200:
        lic_url = None
    else:
        lic_url = extract_license_from_html(resp.text)
    with cache_lock:
        license_cache[base_id] = lic_url
    return lic_url

def sha1_bytes(b):
    return hashlib.sha1(b).hexdigest()

def read_bytes_safe(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return b""

def sanitize_arxiv_id(aid):
    aid = re.sub(r"[\u2010-\u2015\u2212\uFE63\uFF0D]", "-", aid)
    return unicodedata.normalize("NFKD", aid).encode("ascii", "ignore").decode()

def strip_version_suffix(arxiv_id):
    return re.sub(r"v\d+$", "", arxiv_id)

def filter_func(tex_bytes):
    return any(env in tex_bytes for env in TEX_KEYWORDS)

def find_tex_files(root_dir):
    root = Path(root_dir)
    exts = ("*.tex", "*.pgf", "*.sty", "*.cls", "*.tikz")
    return [str(p) for ext in exts for p in root.rglob(ext)]

def load_done_set(path):
    if not path.exists():
        return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f if line.strip())
    except Exception:
        return set()

def append_done(path, base_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(base_id + "\n")

def safe_extract_tarball(tarbytes, extract_path):
    try:
        with tarfile.open(fileobj=io.BytesIO(tarbytes), mode="r:*") as tar:
            tar.extractall(path=extract_path)
            return True
    except tarfile.ReadError:
        pass
    except Exception:
        pass
    try:
        decompressed = gzip.decompress(tarbytes)
    except Exception:
        return False
    try:
        with tarfile.open(fileobj=io.BytesIO(decompressed), mode="r:*") as tar:
            tar.extractall(path=extract_path)
            return True
    except tarfile.ReadError:
        out_path = os.path.join(extract_path, "main.tex")
        try:
            with open(out_path, "wb") as f:
                f.write(decompressed)
            return True
        except Exception:
            return False
    except Exception:
        return False

def latexpand(tex_file_path):
    with NamedTemporaryFile(buffering=0) as tmp:
        path = os.path.dirname(tex_file_path) or "."
        file = os.path.basename(tex_file_path)
        cmd = ["latexpand", "--keep-comments", file, "--output", tmp.name]
        try:
            subprocess.run(cmd, cwd=path, stdout=DEVNULL, stderr=DEVNULL, check=True, timeout=LATEXPAND_TIMEOUT)
            tmp.seek(0)
            return tmp.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return None

def make_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": "datikz/5.0 (contact: christian.greisinger@utn.de)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"})
    return s

def make_oai_session():
    s = requests.Session()
    s.headers.update({
        "User-Agent": "datikz/5.0 (contact: christian.greisinger@utn.de)",
        "Accept": "application/xml, text/xml;q=0.9, */*;q=0.8"})
    return s

def request_with_retries(session, url, throttle_s, max_tries=4):
    for attempt in range(1, max_tries + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT)
            time.sleep(throttle_s + random.uniform(0, 0.5))
            if resp.status_code == 200:
                return resp
            if resp.status_code in (403, 404, 410):
                return resp
            if resp.status_code in (429, 503):
                ra = resp.headers.get("Retry-After")
                if ra and ra.isdigit():
                    time.sleep(min(120, int(ra)))
                else:
                    time.sleep(min(60.0, 2.0 * attempt))
                continue
        except Exception:
            pass
        time.sleep(min(10.0, 0.8 * attempt))
    return None

def fetch_max_version_abs(session, base_id, throttle_s, version_cache, cache_lock: threading.Lock):
    with cache_lock:
        if base_id in version_cache:
            return int(version_cache[base_id])
    url = f"{ARXIV_ABS_URL}{base_id}"
    resp = request_with_retries(session, url, throttle_s=throttle_s)
    if resp is None or resp.status_code != 200:
        vmax = 1
    else:
        vers = re.findall(r"\[v(\d+)\]", resp.text)
        vmax = max(map(int, vers)) if vers else 1
    with cache_lock:
        version_cache[base_id] = vmax
    return vmax

def download_eprint_tar(session, versioned_id, throttle_s):
    url = f"{ARXIV_EPRINT_URL}{versioned_id}"
    resp = request_with_retries(session, url, throttle_s=throttle_s)
    if resp is None:
        return None
    if resp.status_code != 200:
        return None
    return resp.content

def write_jsonl_if_nonempty(out_file, records):
    if not records:
        return 0
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, out_file)
    return len(records)

def extract_snippets_from_tarbytes(base_id, version, tarbytes, license_url=None):
    failures = 0
    version_tag = f"v{version}"
    versioned_id = f"{base_id}{version_tag}"
    license_category = classify_license(license_url)
    records = []
    with tempfile.TemporaryDirectory() as tmpdir:
        if not safe_extract_tarball(tarbytes, tmpdir):
            return []
        tex_files = find_tex_files(tmpdir)
        if not tex_files:
            return []
        for tex in tex_files:
            if failures > MAX_FAILURES:
                break
            raw_bytes = read_bytes_safe(tex)
            file_sha1 = sha1_bytes(raw_bytes) if raw_bytes else ""
            expanded = latexpand(tex)
            content_to_check = expanded
            is_latexpand = expanded is not None
            if expanded is None:
                failures += 1
                try:
                    with open(tex, "r", encoding="utf-8", errors="replace") as f:
                        content_to_check = f.read()
                except Exception:
                    continue
            if content_to_check and filter_func(content_to_check.encode("utf-8", errors="ignore")):
                records.append({
                    "text": content_to_check,
                    "meta": {
                        "timestamp": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "yymm": base_id[:4],
                        "arxiv_id": base_id,
                        "arxiv_version": version,
                        "version": version_tag,
                        "versioned_id": versioned_id,
                        "url": f"{ARXIV_ABS_URL}{base_id}",
                        "source": "arxiv",
                        "license_url": license_url,
                        "license_category": license_category,
                        "tex_relpath": os.path.relpath(tex, tmpdir),
                        "tex_file_sha1": file_sha1,
                        "tex_is_latexpand": bool(is_latexpand),
                    }
                })
    return records

def fetch_and_process_version_to_file(session, base_id, version, out_file, throttle_s, resume=True, license_url=None):
    version_tag = f"v{version}"
    versioned_id = f"{base_id}{version_tag}"
    if resume and out_file.exists() and out_file.stat().st_size > 0:
        return True, f"[{versioned_id}] Already exists, skipping.", 0
    tarbytes = download_eprint_tar(session, versioned_id, throttle_s=throttle_s)
    if tarbytes is None:
        return False, f"[{versioned_id}] Download failed.", 0
    records = extract_snippets_from_tarbytes(base_id, version, tarbytes, license_url=license_url)
    n = write_jsonl_if_nonempty(out_file, records)
    if n == 0:
        try:
            if out_file.exists():
                out_file.unlink()
        except Exception:
            pass
        return True, f"[{versioned_id}] 0 snippets (no file written).", 0
    return True, f"[{versioned_id}] Wrote {n} snippet(s) to {out_file.name}", n

def is_critical_time():
    now = datetime.datetime.utcnow().time()
    return dtime(2, 0) <= now < dtime(4, 0)

# def month_range(start_date, end_date):
#     start = datetime.datetime.strptime(start_date, "%Y-%m-%d")
#     end = datetime.datetime.strptime(end_date, "%Y-%m-%d")
#     current = start
#     while current < end:
#         next_month = (current.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
#         yield current.date(), (next_month - datetime.timedelta(days=1)).date()
#         current = next_month

def date_range_chunks(start_date, end_date, chunk_days=7):
    start = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()
    current = start
    while current < end:
        chunk_until = min(current + datetime.timedelta(days=chunk_days - 1), end)
        yield current, chunk_until
        current = chunk_until + datetime.timedelta(days=1)

def parse_record(record):
    try:
        arxiv_id = record.find(".//arxiv:id", namespaces=NAMESPACES).text
        created_el = record.find(".//arxiv:created", namespaces=NAMESPACES)
        created_date = datetime.datetime.strptime(created_el.text, "%Y-%m-%d").date()
        return arxiv_id, created_date
    except Exception:
        return None, None

def fetch_records_monthly(oai_session, from_date, until_date, resume_token_file, throttle_s):
    if is_critical_time():
        print(f"[!] OAI critical window (02:00–04:00 UTC). Sleeping 2h.")
        time.sleep(7200)
    token = None
    if os.path.exists(resume_token_file):
        with open(resume_token_file, "r", encoding="utf-8") as f:
            token = f.read().strip()
    if token:
        params = {"verb": "ListRecords", "resumptionToken": token}
    else:
        params = {"verb": "ListRecords", "metadataPrefix": "arXiv", "from": from_date, "until": until_date}
    while True:
        last_error = None
        for oai_url in OAI_URLS:
            try:
                resp = oai_session.get(
                    oai_url,
                    params=params,
                    timeout=(30, 300),
                )
                resp.raise_for_status()
                break
            except Exception as e:
                last_error = e
        else:
            raise RuntimeError(f"All OAI endpoints failed: {last_error}")

        # for attempt in range(1, OAI_MAX_RETRIES + 1):
        #     try:
        #         resp = oai_session.get(
        #             OAI_URL,
        #             params=params,
        #             timeout=(30, OAI_REQUEST_TIMEOUT),
        #         )
        #         time.sleep(throttle_s + random.uniform(0, 1.0))
        #         resp.raise_for_status()
        #         break
        #     except requests.exceptions.ReadTimeout as e:
        #         sleep_s = min(900, 30 * attempt)
        #         print(f"[!] OAI read timeout attempt {attempt}/{OAI_MAX_RETRIES}: {e} | sleeping {sleep_s}s")
        #         time.sleep(sleep_s)
        #     except Exception as e:
        #         sleep_s = min(900, 30 * attempt)
        #         print(f"[!] OAI request failed attempt {attempt}/{OAI_MAX_RETRIES}: {e} | sleeping {sleep_s}s")
        #         time.sleep(sleep_s)
        # else:
        #     raise RuntimeError(f"OAI failed after {OAI_MAX_RETRIES} attempts for params={params}")

        # try:
        #     resp = oai_session.get(OAI_URL, params=params, timeout=REQUEST_TIMEOUT)
        #     time.sleep(throttle_s + random.uniform(0, 1.0))
        #     resp.raise_for_status()
        # except Exception as e:
        #     print(f"[!] OAI request failed: {e} | sleeping 30s")
        #     time.sleep(30)
        #     continue
        root = etree.fromstring(resp.content)
        records = root.findall(".//oai:record", namespaces=NAMESPACES)
        for rec in records:
            yield rec
        token_el = root.find(".//oai:resumptionToken", namespaces=NAMESPACES)
        if token_el is None or not (token_el.text or "").strip():
            if os.path.exists(resume_token_file):
                os.remove(resume_token_file)
            break
        token = token_el.text.strip()
        with open(resume_token_file, "w", encoding="utf-8") as f:
            f.write(token)
        params = {"verb": "ListRecords", "resumptionToken": token}
        time.sleep(throttle_s + random.uniform(0, 1.0))

_thread_local = threading.local()

def get_thread_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = make_session()
        _thread_local.session = s
    return s

def process_paper(base_id, vmax, root_dir, args, license_url=None):
    session = get_thread_session()
    final_out = root_dir / "diffs_test" / "final_version" / f"{base_id}.jsonl"
    if args.resume and final_out.exists() and final_out.stat().st_size > 0:
        final_has_tikz = True
        n_final = 0
    else:
        ok, msg, n_final = fetch_and_process_version_to_file(
            session=session,
            base_id=base_id,
            version=vmax,
            out_file=final_out,
            throttle_s=args.throttle,
            resume=args.resume,
            license_url=license_url)
        final_has_tikz = (n_final > 0) or (final_out.exists() and final_out.stat().st_size > 0)
    if args.require_final_tikz and not final_has_tikz:
        try:
            if final_out.exists() and final_out.stat().st_size == 0:
                final_out.unlink()
        except KeyboardInterrupt:
            raise
        except Exception:
            pass
        return {"base_id": base_id, "vmax": vmax, "processed": False, "reason": "final_no_tikz"}
    if vmax >= 2 and (final_has_tikz or not args.require_final_tikz):
        for v in range(1, vmax):
            out_file = root_dir / "diffs_test" / f"v{v}" / f"{base_id}.jsonl"
            _ok, _msg, _n = fetch_and_process_version_to_file(
                session=session,
                base_id=base_id,
                version=v,
                out_file=out_file,
                throttle_s=args.throttle,
                resume=args.resume,
                license_url=license_url)
    return {"base_id": base_id, "vmax": vmax, "processed": True, "reason": "ok"}

def load_json_safe(path, default):
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def atomic_write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)

def main():
    args = argparse_args()
    root_dir = Path(args.root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    (root_dir / "diffs_test").mkdir(parents=True, exist_ok=True)
    (root_dir / "diffs_test" / "final_version").mkdir(parents=True, exist_ok=True)
    oai_state_dir = Path(args.oai_state_dir) if args.oai_state_dir else (root_dir / "oai")
    oai_state_dir.mkdir(parents=True, exist_ok=True)
    end_date = args.end_date.strip() or datetime.datetime.utcnow().date().isoformat()
    license_cache_path = Path(args.license_cache)
    license_cache = load_json_safe(license_cache_path, {})
    if not isinstance(license_cache, dict):
        license_cache = {}
    cache_path = Path(args.version_cache)
    version_cache = load_json_safe(cache_path, {})
    try:
        version_cache = {sanitize_arxiv_id(k): int(v) for k, v in version_cache.items()}
    except Exception:
        version_cache = {}
    cache_lock = threading.Lock()
    oai_session = make_oai_session()
    abs_session = make_session()
    max_inflight = args.max_inflight if args.max_inflight > 0 else max(1, 20 * args.num_workers)
    print(f"[INFO] Monthly TikZ diff extraction")
    print(f"[INFO] start_date={args.start_date}  end_date={end_date}")
    print(f"[INFO] num_workers={args.num_workers} throttle={args.throttle}s max_inflight={max_inflight}")
    print(f"[INFO] root_dir={root_dir}")
    print(f"[INFO] oai_state_dir={oai_state_dir}")
    print(f"[INFO] version_cache={cache_path}")
    state_dir = Path(args.state_dir) if args.state_dir else (root_dir / "diffs_test" / "state")
    state_dir.mkdir(parents=True, exist_ok=True)
    def checkpoint_cache():
        with cache_lock:
            atomic_write_json(cache_path, version_cache)
            atomic_write_json(license_cache_path, license_cache)
    # for month_from, month_until in month_range(args.start_date, end_date):
    for month_from, month_until in date_range_chunks(args.start_date, end_date, chunk_days=7):
        print(f"\n--- Month: {month_from} to {month_until} ---")
        token_file = oai_state_dir / f"resume_{month_from}.token"
        done_file = state_dir / f"done_{month_from}.txt"
        done_ids = load_done_set(done_file)
        print(f"[INFO] Loaded {len(done_ids)} already-done IDs for {month_from}")
        seen_ids = set()
        processed_count = 0
        def handle_result(result):
            nonlocal processed_count
            base_id = (result or {}).get("base_id")
            if base_id and base_id not in done_ids:
                done_ids.add(base_id)
                append_done(done_file, base_id)
            processed_count += 1
            if processed_count % args.save_state_every == 0:
                checkpoint_cache()
        try:
            with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
                futures = set()
                pbar = tqdm(desc=f"papers ({month_from})", unit="paper", dynamic_ncols=True)
                def submit_paper(base_id):
                    vmax = fetch_max_version_abs(abs_session, base_id, args.throttle, version_cache, cache_lock)
                    license_url = fetch_license_abs(abs_session, base_id, args.throttle, license_cache, cache_lock)
                    return pool.submit(process_paper, base_id, vmax, root_dir, args, license_url)
                for rec in fetch_records_monthly(
                    oai_session=oai_session,
                    from_date=month_from.isoformat(),
                    until_date=month_until.isoformat(),
                    resume_token_file=str(token_file),
                    throttle_s=args.throttle):
                    arxiv_id, created = parse_record(rec)
                    if arxiv_id is None or created is None:
                        continue
                    if not (month_from <= created <= month_until):
                        continue
                    base_id = sanitize_arxiv_id(strip_version_suffix(arxiv_id))
                    if base_id in done_ids:
                        continue
                    if base_id in seen_ids:
                        continue
                    seen_ids.add(base_id)
                    futures.add(submit_paper(base_id))
                    if len(futures) >= max_inflight:
                        fut = next(as_completed(futures))
                        futures.remove(fut)
                        result = fut.result()
                        handle_result(result)
                        pbar.update(1)
                for fut in as_completed(futures):
                    result = fut.result()
                    handle_result(result)
                    pbar.update(1)
                pbar.close()
        finally:
            checkpoint_cache()
        print(f"[INFO] Month done. cached versions={len(version_cache)}")
        print(f"[~] Sleeping {args.sleep_between_months:.0f}s before next month…")
        time.sleep(args.sleep_between_months)
    print("\n=== DONE ===")

if __name__ == "__main__":
    main()