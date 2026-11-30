import os
import re
import signal
import json
import traceback
import logging
import argparse

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from nltk.tokenize import sent_tokenize
from multiprocessing import get_context
from collections import namedtuple
from textwrap import dedent
from subprocess import check_output, CalledProcessError
from re import DOTALL, MULTILINE, findall, finditer, escape, search, split, sub
from TexSoup import TexSoup

from datikz.loaders.arxiv.demacro import TexDemacro, Error as DemacroError
from datikz.loaders.utils import clean_tikz_code

logging.basicConfig(
    filename="extractor.log",
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

EXTERNAL_DEPENDENCY_PATTERNS = [
    r'\\includegraphics(\[[^\]]*\])?\{[^}]*\}',
    r'\\input(\[[^\]]*\])?\{[^}]*\}',
    r'\\includepdf(\[[^\]]*\])?\{[^}]*\}',
    r'\\csvreader(\[[^\]]*\])?\s*\{[^}]*\}',
    r'\\pgfplotstableread(\[[^\]]*\])?\s*\{[^}]*\}',
    r'\\addplot\s+table(\[[^\]]*\])?\s*\{[^}]*\}',
    r'\\addplot\s+graphics(\[[^\]]*\])?\s*\{[^}]*\}',
]

DEFAULT_PREAMBLE = r"""
\documentclass[tikz]{standalone}
\usepackage{tikz}
\usepackage{pgfplots}
\usetikzlibrary{arrows.meta, decorations.pathreplacing, positioning, shapes, calc}
"""

SUPPORTED_ENVIRONMENTS = ["tikzpicture", "circuitikz", "tikzcd"]

SAME_ENV = True
REM_EXT = True
OTHER_IMG = True
TEXT_MENTION = True

TIMEOUT = 60
MAX_TIKZ_LENGTH = 10000

Tikz = namedtuple("TikZ", ['code', 'caption', 'label'])

def list_texlive_classes():
    try:
        texmfdist = check_output(["kpsewhich", "--var-value=TEXMFDIST"])
        texmf_path = texmfdist.strip().decode()
        cls_path = os.path.join(texmf_path, "ls-R")
        with open(cls_path, 'r', encoding='utf-8', errors='ignore') as f:
            return [line.strip().removesuffix(".cls") for line in f if line.endswith(".cls\n")]
    except (CalledProcessError, FileNotFoundError, OSError) as e:
        print(f"[WARN] Could not list TeX classes: {e}")
        return []

def extract_preamble(tex):
    include = ["documentclass", "tikz", "tkz", "pgf"]
    packages = ["inputenc", "fontenc", "fontspec", "amsmath", "amssymb", "color"]
    exclude = [r"\new", r"\renew"]
    preamble, *_ = tex.partition(r"\begin{document}")
    try:
        soup = TexSoup(preamble)
        statements = map(str, soup.children)
    except Exception as e:
        # print(f"[WARN] TexSoup failed to parse preamble: {e}")
        statements = preamble.splitlines()
    imports, macros = [], []
    tex_classes = list_texlive_classes()
    for stmt in statements:
        line = stmt.strip()
        if line.startswith("%") or not line:
            continue
        if any(line.startswith(pat) for pat in exclude):
            continue
        if any(pat in stmt for pat in include) or (line.startswith(r"\usepackage") and any(p in stmt for p in packages)):
            if line.startswith(r"\documentclass") and not any(c in stmt for c in tex_classes):
                imports.append(r"\documentclass{article}")
            else:
                imports.append(stmt)
        else:
            macros.append(stmt)
    return "\n".join(imports).strip(), "\n".join(macros).strip()

def expand_macros(macros, content, expand=True):
    try:
        ts = TexDemacro(macros=macros)
        return ts.process(content) if expand else "\n\n".join(ts.find(content)).strip()
    except (DemacroError, RecursionError, TypeError) as e:
        # print(f"[WARN] Failed to expand macros: {e}")
        return content if expand else ""

def extract_color_definitions(macros, tikz_code):
    # definecolor_regex = r'^\s*\\definecolor(?:\[\w+?\])?\{(\w+?)\}\{\w+?\}\{.+?\}'
    definecolor_regex = r'^\s*\\definecolor(?:\[\w+?\])?\{([a-zA-Z0-9_\-]+)\}\{\w+?\}\{.+?\}'
    matches = []
    for color in finditer(definecolor_regex, macros, MULTILINE):
        name, definition = color.group(1), color.group().strip()
        if search(rf"\\b{name}\\b", tikz_code):
            matches.append(definition)
    return "\n".join(matches).strip()

def extract_label(figure_code):
    match = re.search(r"\\label\{([^\}]+)\}", figure_code)
    return match.group(1).strip() if match else ""

def split_paragraphs(text):
    return [p.strip() for p in split(r'\n\s*\n|(?=\\(?:chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\{)|(?=\\begin\{)', text) if p.strip()]

def extract_text_mentions(tex, tikz_labels, min_len=10, max_len=1000, N=1, M=3):
    paragraphs = split_paragraphs(tex)
    ref_pattern = re.compile(r'\\(?:ref|cref|autoref)\{([^}]+)\}')
    mentions = defaultdict(set)
    for para in paragraphs:
        matches = ref_pattern.findall(para)
        if not matches:
            continue
        para_len = len(para)
        refs_in_para = {
            ref.strip()
            for match in matches
            for ref in match.split(',')
            if ref.strip() in tikz_labels
        }
        if not refs_in_para:
            continue
        if para_len < min_len or para_len > max_len:
            sentences = sent_tokenize(para)
            for i, sent in enumerate(sentences):
                local_matches = ref_pattern.findall(sent)
                local_refs = {
                    ref.strip()
                    for match in local_matches
                    for ref in match.split(',')
                    if ref.strip() in tikz_labels
                }
                if not local_refs:
                    continue
                context = ' '.join(sentences[max(0, i - N):min(len(sentences), i + 1 + M)])
                for ref in local_refs:
                    mentions[ref].add(context)
        else:
            for ref in refs_in_para:
                mentions[ref].add(para)
    return {ref: list(texts) for ref, texts in mentions.items()}

def extract_caption(figure):
    try:
        if "\\caption{" not in figure:
            return ""
        _, _, caption_block = figure.partition(r"\caption{")
        caption, unmatched = "", 1
        for c in caption_block:
            if c == "{":
                unmatched += 1
            elif c == "}":
                unmatched -= 1
            if unmatched == 0:
                break
            caption += c
        return caption.strip()
    except Exception as e:
        print(f"[WARN] Failed to extract caption: {e}")
        return ""

def remove_unmatched_delimiters(text, open_delim, close_delim):
    open_count = text.count(open_delim)
    close_count = text.count(close_delim)
    if open_count > close_count:
        for _ in range(open_count - close_count):
            idx = text.rfind(open_delim)
            if idx != -1:
                text = text[:idx] + text[idx+len(open_delim):]
    elif close_count > open_count:
        for _ in range(close_count - open_count):
            idx = text.rfind(close_delim)
            if idx != -1:
                text = text[:idx] + text[idx+len(close_delim):]
    return text

def remove_unmatched_unescaped(text, open_char, close_char):
    opens = len(findall(rf'(?<!\\){escape(open_char)}', text))
    closes = len(findall(rf'(?<!\\){escape(close_char)}', text))
    if opens > closes:
        for _ in range(opens - closes):
            idx = text.rfind(open_char)
            if idx != -1 and text[idx-1] != '\\':
                text = text[:idx] + text[idx+1:]
    elif closes > opens:
        for _ in range(closes - opens):
            idx = text.rfind(close_char)
            if idx != -1 and text[idx-1] != '\\':
                text = text[:idx] + text[idx+1:]
    return text

def count_unescaped_dollars(text):
    return len(findall(r'(?<!\\)\$', text))

def remove_unmatched_dollars(text):
    unescaped_dollars = count_unescaped_dollars(text)
    if unescaped_dollars % 2 != 0:
        parts = list(finditer(r'(?<!\\)\$', text))
        if parts:
            idx = parts[-1].start()
            text = text[:idx] + text[idx+1:]
    return text

def pre_clean_math_delimiters(text):
    text = remove_unmatched_dollars(text)
    text = remove_unmatched_delimiters(text, r"\(", r"\)")
    text = remove_unmatched_delimiters(text, r"\[", r"\]")
    # text = remove_unmatched_delimiters(text, r"\{", r"\}")
    text = remove_unmatched_unescaped(text, '{', '}')
    return text

def clean_caption(caption, macros):
    expanded = expand_macros(macros, caption)
    cleaned = pre_clean_math_delimiters(expanded)
    try:
        cap_soup = TexSoup(cleaned, tolerance=1)
        for label in cap_soup.find_all("label"):
            label.delete()
        return " ".join(str(cap_soup).split())
    except Exception as e:
        print(f"[WARN] Failed to clean caption: {e}")
        print(f"[DEBUG] Problematic caption content: {repr(caption)}")
        return " ".join(cleaned.split())

def lines_startwith(text, prefix):
    return all(line.lstrip().startswith(prefix) for line in text.strip().splitlines() if line.strip())

def lines_removeprefix(text, prefix):
    return "\n".join(line.lstrip()[len(prefix):] if line.lstrip().startswith(prefix) else line for line in text.splitlines())

def clean_code(code, prefix):
    try:
        code = clean_tikz_code(code)
        code = dedent(code.strip())
        prefix = clean_tikz_code(prefix)
        prefix = dedent(prefix.strip())
        if lines_startwith(code, "%"):
            return dedent(lines_removeprefix(code, "%"))
        elif prefix and prefix in code:
            return code.replace(prefix, "", 1).strip()
        return code
    except Exception as e:
        print(f"[WARN] Failed to clean code: {e}")
        return code

def replace_graphics(tikz_code):
    try:
        graphicx_regex = r'(\\includegraphics\*?(?:\[.*?\]){0,2})\{.+?\}'
        return sub(graphicx_regex, r'\1{example-image}', tikz_code)
    except Exception as e:
        print(f"[WARN] Failed to replace graphics: {e}")
        return tikz_code

def remove_external_dependencies(code):
    for pattern in EXTERNAL_DEPENDENCY_PATTERNS:
        code = sub(pattern, '', code, flags=MULTILINE)
    return code

def remove_empty_lines(code):
    return "\n".join([line for line in code.splitlines() if line.strip()])

def trim_environment_block(code, env):
    try:
        code = sub(rf"(?s)^.*?\\begin{{{env}}}", rf"\\begin{{{env}}}", code)
        code = sub(rf"\\end{{{env}}}.*$", rf"\\end{{{env}}}", code)
        return code.strip()
    except Exception as e:
        print(f"[WARN] Failed to trim environment block: {e}")
        return code

def build_tikz_document(env, tikz_code, imports, macros):
    try:
        if not isinstance(tikz_code, str):
            print("[build_tikz_document] tikz_code not string, skipping.")
            return ""
        tikz_code = tikz_code.strip()
        if SAME_ENV:
            preamble = r"\documentclass[tikz]{standalone}"
            clean_imports = []
            for line in imports.splitlines():
                line = line.strip()
                if line.startswith(r"\documentclass"):
                    continue
                if any(line.startswith(prefix) for prefix in (r"\usepackage", r"\usetikzlibrary", r"\tikzset", r"\tikzstyle", r"\newcommand", r"\def")):
                    clean_imports.append(line)
            if not clean_imports and not OTHER_IMG:
                clean_imports = DEFAULT_PREAMBLE
            if REM_EXT:
                tikz_code = remove_external_dependencies(tikz_code)
                tikz_code = remove_empty_lines(tikz_code)
            colors = extract_color_definitions(macros, tikz_code)
            if colors:
                preamble += f"\n\n{colors}"
            used_macros = expand_macros(macros, tikz_code, expand=False)
            if used_macros:
                preamble += f"\n\n{used_macros}"
            if env:
                tikz_code = trim_environment_block(tikz_code, env)
            return "\n\n".join([
                preamble,
                "\n".join(clean_imports).strip(),
                r"\begin{document}",
                tikz_code.strip(),
                r"\end{document}"
            ])
        else:
            tikz_code = replace_graphics(tikz_code)
            used_macros = expand_macros(macros, tikz_code, expand=False)
            colors = extract_color_definitions(macros, tikz_code)
            preamble = imports
            if colors:
                preamble += f"\n\n{colors}"
            if used_macros:
                preamble += f"\n\n{used_macros}"
            return "\n\n".join([preamble, r"\begin{document}", tikz_code, r"\end{document}"])
    except Exception as e:
        print(f"[build_tikz_document] ERROR: {e}")
        return ""
    
def extract_prefix(text, idx):
    head = text[:idx].split("\\begin{document}")[0]
    lines = head.splitlines()
    seen = set()
    pkg_lines = []
    for l in lines:
        if search(r"\\(?:usepackage|usetikzlibrary|newcommand|def|tikzset|tikzstyle)", l):
            l = l.strip()
            if l and l not in seen:
                pkg_lines.append(l)
                seen.add(l)
    if pkg_lines:
        return "\n".join(["\\documentclass[tikz]{standalone}"] + pkg_lines)
    return DEFAULT_PREAMBLE

def find_surrounding_figure_caption(tex, code_start, code_end):
    figure_env_regex = re.compile(r"\\begin\{figure\}(.*?)\\end\{figure\}", DOTALL)
    for match in figure_env_regex.finditer(tex):
        f_start, f_end = match.span()
        if f_start <= code_start and code_end <= f_end:
            block = match.group(1)
            caption_match = search(r"\\caption\{(.*?)\}", block, DOTALL)
            label_match = re.search(r"\\label\{(.*?)\}", block, DOTALL)
            caption = caption_match.group(1).strip() if caption_match else ""
            label = label_match.group(1).strip() if label_match else ""
            return caption, label
    return "", ""

def extract_figures_with_tikz(tex):
    try:
        if OTHER_IMG:
            env_pattern = rf"\\begin\{{({'|'.join(SUPPORTED_ENVIRONMENTS)})\}}(\[[^\]]*\])?"
            pattern = re.compile(env_pattern + r".*?\\end\{\1\}", DOTALL)
            for match in pattern.finditer(tex):
                code = match.group(0).strip()
                if len(code) > MAX_TIKZ_LENGTH:
                    # print(f"[extract_figures] Skipping large TikZ block ({len(code)} chars).")
                    continue
                env = match.group(1)
                start, end = match.span()
                prefix = extract_prefix(tex, start)
                caption, label = find_surrounding_figure_caption(tex, start, end)
                yield env, code, prefix, caption, label
        else:
            env = 'tikzpicture'
            figure_regex = r"\\begin{figure}(.*?)\\end{figure}"
            tikz_regex = r"(([^\n]*?)\\begin{tikzpicture}.*?\\end{tikzpicture})"
            for figure in findall(figure_regex, tex, DOTALL):
                if figure.count(r"\begin{tikzpicture}") == 1:
                    tikz = search(tikz_regex, figure, DOTALL)
                    if tikz:
                        code = tikz.group()
                        if len(code) > MAX_TIKZ_LENGTH:
                            # print(f"[extract_figures] Skipping large TikZ code in figure.")
                            continue
                        caption = extract_caption(figure)
                        label = extract_label(figure)
                        yield env, tikz.group(), tikz.group(2), caption, label
            for tikz, prefix in findall(tikz_regex, tex, DOTALL):
                yield env, tikz, prefix, "", ""
    except Exception as e:
        print(f"[extract_figures_with_tikz] ERROR: {e}")

class TikzFinder:
    def __init__(self, tex):
        self.tex = self._validate(tex)
        self.imports, self.macros = extract_preamble(self.tex)

    def _validate(self, tex):
        try:
            tex = tex.strip()
            has_docclass = r"\documentclass" in tex
            has_begin = r"\begin{document}" in tex
            has_end = r"\end{document}" in tex
            if not has_docclass and not has_begin and not has_end:
                # print("[TikzFinder] Missing full LaTeX structure — adding default preamble.")
                return "\n".join([
                    DEFAULT_PREAMBLE.strip(),
                    r"\begin{document}",
                    tex,
                    r"\end{document}"
                ])
            if not has_docclass:
                # print("[TikzFinder] Adding missing \\documentclass.")
                tex = DEFAULT_PREAMBLE.strip() + "\n\n" + tex
            if not has_begin or not has_end:
                # print("[TikzFinder] Document missing begin/end — patching.")
                parts = tex.split(r"\end{document}", 1)
                tex = r"\begin{document}" + "\n" + parts[0] + "\n" + r"\end{document}"
                if len(parts) > 1:
                    tex += "\n" + parts[1]
            return tex.strip()
        except Exception as e:
            print(f"[TikzFinder:_validate] ERROR: {e}")
            return "\n".join([
                DEFAULT_PREAMBLE.strip(),
                r"\begin{document}",
                tex if isinstance(tex, str) else "",
                r"\end{document}"
            ])

    def find(self):
        found = set()
        for env, tikz_code, prefix, caption_raw, label in extract_figures_with_tikz(self.tex):
            cleaned_code = clean_code(tikz_code, prefix)
            if cleaned_code in found:
                continue
            found.add(cleaned_code)
            caption = clean_caption(caption_raw, self.macros)
            full_doc = build_tikz_document(env, cleaned_code, self.imports, self.macros)
            yield Tikz(full_doc, caption, label)

    def __call__(self):
        yield from self.find()

def _process_tikz(text):
    return [
        {"caption": tikz.caption, "code": tikz.code, "label": tikz.label}
        for tikz in TikzFinder(tex=text).find()
    ]

def _process_tikz_with_text_mention(text):
    results = []
    tikz_finder = TikzFinder(tex=text)
    figures = list(tikz_finder.find())
    label_to_tikz = {
        tikz.label: tikz
        for tikz in figures
        if tikz.label
    }
    mentions = extract_text_mentions(text, tikz_labels=list(label_to_tikz.keys()))
    for tikz in figures:
        entry = {
            "caption": tikz.caption,
            "code": tikz.code
        }
        if TEXT_MENTION and tikz.label and tikz.label in mentions:
            entry["text_mentions"] = mentions[tikz.label]
        results.append(entry)
    return results

class TimeoutException(Exception): pass

def handler(signum, frame): raise TimeoutException()

def iter_jsonl(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def extract_tikz_from_raw_jsonl(jsonl_path, tikz_version, per_doc_timeout):
    extracted = []
    for doc_idx, rec in enumerate(iter_jsonl(jsonl_path)):
        text = rec.get("text", "")
        meta = rec.get("meta", {}) or {}
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            signal.signal(signal.SIGALRM, handler)
            signal.alarm(per_doc_timeout)
            if TEXT_MENTION:
                tikz_list = _process_tikz_with_text_mention(text)
            else:
                tikz_list = _process_tikz(text)
        except TimeoutException:
            logging.warning(f"[TIMEOUT] {jsonl_path.name} doc_idx={doc_idx}")
            tikz_list = []
        except Exception as e:
            logging.error(f"[ERROR] extraction failed {jsonl_path.name} doc_idx={doc_idx}: {e}")
            logging.error(traceback.format_exc())
            tikz_list = []
        finally:
            signal.alarm(0)
        for fig_idx, tikz in enumerate(tikz_list):
            out = {
                "tikz_version": tikz_version,
                "caption": tikz.get("caption", ""),
                "code": tikz.get("code", ""),
                "source_doc_idx": doc_idx,
                "source_fig_idx": fig_idx,
                "versioned_id": meta.get("versioned_id", ""),
            }
            if "label" in tikz:
                out["label"] = tikz.get("label", "")
            if TEXT_MENTION and "text_mentions" in tikz:
                out["text_mentions"] = tikz.get("text_mentions", [])
            extracted.append(out)
    return extracted

def process_one_paper(args_tuple):
    (paper_id, diffs_dir_str, output_dir_str, base_name, per_doc_timeout, resume) = args_tuple
    diffs_dir = Path(diffs_dir_str)
    output_dir = Path(output_dir_str)
    out_path = output_dir / f"{paper_id}.json"
    if resume and out_path.exists() and out_path.stat().st_size > 0:
        return (paper_id, "skip_exists", 0)
    final_path = diffs_dir / "final_version" / f"{paper_id}.jsonl"
    if not final_path.exists():
        return (paper_id, "skip_no_final_file", 0)
    version_paths = []
    for p in sorted(diffs_dir.glob("v*")):
        if not p.is_dir():
            continue
        if not re.fullmatch(r"v\d+", p.name):
            continue
        cand = p / f"{paper_id}.jsonl"
        if cand.exists():
            version_paths.append((p.name, cand))
    version_paths.append(("final_version", final_path))
    all_entries = []
    by_version_count = {}
    for ver, path in version_paths:
        extracted = extract_tikz_from_raw_jsonl(path, tikz_version=ver, per_doc_timeout=per_doc_timeout)
        by_version_count[ver] = len(extracted)
        all_entries.extend(extracted)
    if by_version_count.get("final_version", 0) == 0:
        try:
            if out_path.exists():
                out_path.unlink()
        except Exception:
            pass
        return (paper_id, "skip_final_no_tikz", 0)
    per_ver_counter = {}
    final_out = []
    for e in all_entries:
        ver = e.get("tikz_version", "")
        i = per_ver_counter.get(ver, 0)
        per_ver_counter[ver] = i + 1
        file_id = f"{base_name}_{paper_id}_{i}_{ver}"
        final_out.append({
            "tikz_version": ver,
            "caption": e.get("caption", ""),
            "code": e.get("code", ""),
            "source_doc_idx": e.get("source_doc_idx", None),
            "source_fig_idx": e.get("source_fig_idx", None),
            "versioned_id": e.get("versioned_id", ""),
            "file_id": file_id,
        })
    if len(final_out) == 0:
        try:
            if out_path.exists():
                out_path.unlink()
        except Exception:
            pass
        return (paper_id, "empty", 0)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(final_out, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_path)
    return (paper_id, "ok", len(final_out))

def argparse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffs_dir", default="datikz/diffs_new", help="Directory containing v*/ and final_version/")
    parser.add_argument("--output_dir", default="datikz/diffs_new_processed", help="Where to write per-paper extracted TikZ JSONs")
    parser.add_argument("--base_name", default="arxiv_diff_new", help="Prefix for file_id, e.g. arxiv_diff")
    parser.add_argument("--num_workers", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    parser.add_argument("--timeout", type=int, default=60, help="Per raw document timeout (seconds)")
    parser.add_argument("--max_papers", type=int, default=0, help="For debugging; 0 means all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)
    args = parser.parse_args()
    return args

def main():
    args = argparse_args()
    diffs_dir = Path(args.diffs_dir)
    final_dir = diffs_dir / "final_version"
    if not final_dir.exists():
        raise FileNotFoundError(f"Missing {final_dir}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_files = sorted(final_dir.glob("*.jsonl"))
    paper_ids = [p.stem for p in final_files]
    if args.max_papers and args.max_papers > 0:
        paper_ids = paper_ids[:args.max_papers]
    print(f"[INFO] Found {len(paper_ids)} papers in final_version")
    print(f"[INFO] diffs_dir={diffs_dir}")
    print(f"[INFO] output_dir={output_dir}")
    print(f"[INFO] workers={args.num_workers}, timeout={args.timeout}s, resume={args.resume}")
    tasks = [(pid, str(diffs_dir), str(output_dir), args.base_name, args.timeout, args.resume) for pid in paper_ids]
    ok = 0
    skipped = 0
    empty = 0
    failed = 0
    total_out = 0
    ctx = get_context("spawn")
    with ctx.Pool(processes=args.num_workers, maxtasksperchild=10) as pool:
        for pid, status, n in tqdm(pool.imap_unordered(process_one_paper, tasks), total=len(tasks), dynamic_ncols=True):
            if status == "ok":
                ok += 1
                total_out += n
            elif status.startswith("skip"):
                skipped += 1
            elif status == "empty":
                empty += 1
            else:
                failed += 1
    print("\n=== DONE ===")
    print(f"ok: {ok}")
    print(f"skipped: {skipped}")
    print(f"empty: {empty}")
    print(f"failed: {failed}")
    print(f"total extracted tikz entries written: {total_out}")

if __name__ == "__main__":
    main()