"""Create numbered contact sheets and a local full-resolution HTML gallery."""
import argparse
import html
import math
import os
from pathlib import Path

from .common import inside, read_records


def preview(root, limit=64):
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    root = Path(root).resolve()
    records = [r for r in read_records(root / "images.jsonl")
               if r.get("storage_status", "local") != "archived"][:limit]
    output = root / "previews"
    output.mkdir(exist_ok=True)
    font = ImageFont.load_default()
    cards = []
    for start in range(0, len(records), 16):
        chunk = records[start:start + 16]
        sheet = Image.new("RGB", (1800, math.ceil(len(chunk) / 4) * 360), "#e8edf2")
        draw = ImageDraw.Draw(sheet)
        for offset, record in enumerate(chunk):
            number = start + offset + 1
            x, y = offset % 4 * 450, offset // 4 * 360
            path = inside(root, record["image_file"])
            draw.rectangle((x + 5, y + 5, x + 444, y + 354), fill="white")
            label = f'{number:04d} | {record.get("versioned_id", "unknown")}'
            draw.text((x + 12, y + 12), label, fill="black", font=font)
            draw.text((x + 12, y + 35), record.get("source_asset", "")[-65:], fill="black", font=font)
            with Image.open(path) as original:
                rgba = original.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                image = ImageOps.contain(background.convert("RGB"), (426, 275))
                sheet.paste(image, (x + 12 + (426 - image.width) // 2, y + 70 + (275 - image.height) // 2))
            url = html.escape(os.path.relpath(path, root), quote=True)
            cards.append(f'<article><h2>{html.escape(label)}</h2><a href="{url}"><img loading="lazy" src="{url}"></a>'
                         f'<p>{html.escape(record.get("source_asset", ""))}</p>'
                         f'<p>{html.escape(record.get("caption_tex", ""))}</p></article>')
        sheet.save(output / f"sheet_{start // 16 + 1:02d}.jpg", quality=93)
    page = '<!doctype html><meta charset="utf-8"><title>Figure candidate review</title>'
    page += '<style>body{font:16px system-ui;background:#eef2f6;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:20px}article{background:white;padding:16px;overflow-wrap:anywhere}img{width:100%;height:300px;object-fit:contain}</style>'
    page += f'<h1>{len(records)} local candidates</h1><p>Click for full resolution. Not visually approved. Numbering follows the manifest; captions may describe multiple panels.</p><main>'
    (root / "gallery.html").write_text(page + "\n".join(cards) + "</main>", encoding="utf-8")
    return root / "gallery.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    print(preview(args.root, args.limit))
