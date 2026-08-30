#!/usr/bin/env python3
"""Quality assurance for the de-identified fetal ultrasound dataset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


PATIENT_RE = re.compile(r"^P_[0-9a-f]{16}$")
FRAME_RE = re.compile(r"^frame_[0-9]{6}\.jpg$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    return parser.parse_args()


def image_paths(root: Path) -> list[Path]:
    return [
        p
        for p in root.rglob("*.jpg")
        if len(p.relative_to(root).parts) == 4
    ]


def count_source_images(root: Path) -> Counter:
    counts = Counter()
    for path in root.rglob("*.jpg"):
        rel = path.relative_to(root)
        if len(rel.parts) >= 4:
            counts[f"{rel.parts[0]}/{rel.parts[1]}"] += 1
    return counts


def make_stratified_sheet(grouped: dict[str, list[Path]], output: Path) -> None:
    rng = random.Random(20260722)
    selected = []
    for group in sorted(grouped):
        paths = grouped[group]
        picks = rng.sample(paths, min(4, len(paths)))
        selected.extend((group, path) for path in picks)
    tile_w, tile_h, columns = 260, 210, 4
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (group, path) in enumerate(selected):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((tile_w - 10, tile_h - 32), Image.LANCZOS)
        x = (index % columns) * tile_w
        y = (index // columns) * tile_h
        sheet.paste(image, (x + (tile_w - image.width) // 2, y + 26))
        draw.text((x + 5, y + 5), group, fill="black")
    sheet.save(output, quality=92)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    paths = image_paths(root)
    unreadable = 0
    exif_present = 0
    non_rgb = 0
    invalid_patient_name = 0
    invalid_frame_name = 0
    dimensions = Counter()
    grouped: dict[str, list[Path]] = defaultdict(list)
    output_counts = Counter()
    patients = defaultdict(set)

    for path in paths:
        rel = path.relative_to(root)
        split, class_name, patient_name, frame_name = rel.parts
        group = f"{split}/{class_name}"
        output_counts[group] += 1
        patients[group].add(patient_name)
        grouped[group].append(path)
        if not PATIENT_RE.fullmatch(patient_name):
            invalid_patient_name += 1
        if not FRAME_RE.fullmatch(frame_name):
            invalid_frame_name += 1
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                dimensions[image.size] += 1
                if image.mode != "RGB":
                    non_rgb += 1
                if len(image.getexif()) > 0:
                    exif_present += 1
        except Exception:
            unreadable += 1

    source_counts = count_source_images(args.source_root.resolve())
    retention = {
        group: round(output_counts[group] / count, 6) if count else 0.0
        for group, count in sorted(source_counts.items())
    }

    audit_path = root / "deidentification_audit.csv"
    audit_counts = Counter()
    audit_rows = 0
    with audit_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            audit_rows += 1
            audit_counts[row["status"]] += 1

    make_stratified_sheet(grouped, root / "qa_stratified_contact_sheet.jpg")
    report = {
        "image_count": len(paths),
        "audit_row_count": audit_rows,
        "audit_status_counts": dict(audit_counts),
        "unreadable_images": unreadable,
        "images_with_exif": exif_present,
        "non_rgb_images": non_rgb,
        "invalid_patient_folder_names": invalid_patient_name,
        "invalid_frame_names": invalid_frame_name,
        "output_frame_counts": dict(sorted(output_counts.items())),
        "output_patient_counts": {
            group: len(values) for group, values in sorted(patients.items())
        },
        "source_frame_counts": dict(sorted(source_counts.items())),
        "frame_retention_fraction": retention,
        "output_dimension_count": len(dimensions),
        "most_common_output_dimensions": [
            {"width": size[0], "height": size[1], "count": count}
            for size, count in dimensions.most_common(20)
        ],
        "ocr_validation_available": False,
        "visual_review_required": True,
    }
    (root / "qa_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
