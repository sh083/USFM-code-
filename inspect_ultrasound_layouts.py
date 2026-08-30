#!/usr/bin/env python3
"""Create privacy-preserving layout previews for ultrasound de-identification."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps


LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.ANTIALIAS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-layouts", type=int, default=48)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    by_layout: dict[tuple[int, int], list[Path]] = defaultdict(list)
    unreadable: list[str] = []
    for path in sorted(args.root.rglob("*.jpg")):
        try:
            with Image.open(path) as image:
                by_layout[image.size].append(path)
        except Exception:
            unreadable.append(hashlib.sha256(str(path).encode()).hexdigest()[:16])

    counts = Counter({size: len(paths) for size, paths in by_layout.items()})
    selected = counts.most_common(args.max_layouts)

    tile_w, tile_h = 260, 220
    columns = 4
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    manifest = []

    for index, (size, count) in enumerate(selected):
        path = by_layout[size][0]
        with Image.open(path) as source:
            image = ImageOps.grayscale(source)
            image.thumbnail((tile_w - 12, tile_h - 42), LANCZOS)
            # This destroys readable text while retaining broad fan/UI geometry.
            radius = max(5.0, min(image.size) / 28.0)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))
            image = ImageOps.autocontrast(image, cutoff=1).convert("RGB")

        x = (index % columns) * tile_w
        y = (index // columns) * tile_h
        px = x + (tile_w - image.width) // 2
        py = y + 26 + (tile_h - 38 - image.height) // 2
        sheet.paste(image, (px, py))
        draw.text((x + 6, y + 6), f"{size[0]}x{size[1]}  n={count}", fill="black")
        manifest.append(
            {
                "width": size[0],
                "height": size[1],
                "count": count,
                "representative_path_sha256_16": hashlib.sha256(
                    str(path).encode()
                ).hexdigest()[:16],
            }
        )

    sheet.save(args.output / "layout_contact_blurred.jpg", quality=92)
    report = {
        "root": str(args.root),
        "total_images": sum(counts.values()),
        "layout_count": len(counts),
        "selected_layout_count": len(selected),
        "selected_image_coverage": sum(count for _, count in selected),
        "unreadable_count": len(unreadable),
        "unreadable_path_hashes": unreadable,
        "layouts": manifest,
    }
    (args.output / "layout_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
