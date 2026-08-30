#!/usr/bin/env python3
"""Top-only de-identification while preserving every source image."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASSES = ("normal717", "simple718", "complex702")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--secret-dir", required=True, type=Path)
    parser.add_argument("--reuse-key", required=True, type=Path)
    parser.add_argument("--top-redact-frac", type=float, default=0.135)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pilot-per-layout", type=int, default=0)
    parser.add_argument("--max-layouts", type=int, default=0)
    return parser.parse_args()


def collect_images(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def select_pilot(
    paths: list[Path], per_layout: int, max_layouts: int
) -> list[Path]:
    if per_layout <= 0:
        return paths
    layouts: dict[tuple[int, int], list[Path]] = defaultdict(list)
    for path in paths:
        try:
            with Image.open(path) as image:
                key = image.size
        except Exception:
            key = (-1, -1)
        if len(layouts[key]) < per_layout:
            layouts[key].append(path)
    ordered = sorted(
        layouts.items(), key=lambda item: (-len(item[1]), item[0])
    )
    if max_layouts > 0:
        ordered = ordered[:max_layouts]
    return [path for _, group in ordered for path in group]


def load_reused_key(source: Path, secret_dir: Path) -> bytes:
    key = source.read_bytes()
    if len(key) < 32:
        raise ValueError(f"Invalid HMAC key: {source}")
    secret_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(secret_dir, 0o700)
    destination = secret_dir / "pseudonym_hmac_key.bin"
    if destination.exists() and destination.read_bytes() != key:
        raise RuntimeError(f"Existing key differs: {destination}")
    if not destination.exists():
        shutil.copyfile(source, destination)
    os.chmod(destination, 0o600)
    return key


def pseudonym(key: bytes, value: str) -> str:
    digest = hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"P_{digest[:16]}"


def source_hash(relative_path: Path) -> str:
    return hashlib.sha256(str(relative_path).encode("utf-8")).hexdigest()[:16]


def infer_structure(root: Path, path: Path) -> tuple[str, str, str]:
    relative = path.relative_to(root)
    if len(relative.parts) < 4:
        raise ValueError(f"Expected split/class/patient/image: {relative}")
    split, class_name, patient_name = relative.parts[:3]
    if split not in SPLITS or class_name not in CLASSES:
        raise ValueError(f"Unexpected hierarchy: {relative}")
    return split, class_name, patient_name


def process_task(task: tuple) -> tuple[dict, dict, str | None]:
    (
        source_path,
        source_relative,
        output_path,
        output_relative,
        patient_id,
        top_fraction,
        quality,
    ) = task
    try:
        with Image.open(source_path) as source:
            width, height = source.size
            top_pixels = int(round(height * top_fraction))
            if top_pixels <= 0 or top_pixels >= height - 16:
                raise ValueError(f"Invalid crop for {width}x{height}")
            rgb = source.convert("RGB")
            cropped = rgb.crop((0, top_pixels, width, height))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(
                output_path,
                format="JPEG",
                quality=quality,
                optimize=True,
                exif=b"",
            )
        public = {
            "source_path_hash": source_hash(source_relative),
            "status": "written",
            "output_relpath": str(output_relative),
            "source_width": width,
            "source_height": height,
            "top_redact_pixels": top_pixels,
            "crop_box": [0, top_pixels, width, height],
            "output_width": width,
            "output_height": height - top_pixels,
        }
        private = {
            "source_relpath": str(source_relative),
            "patient_pseudonym": patient_id,
            "output_relpath": str(output_relative),
            "status": "written",
        }
        return public, private, str(output_path)
    except Exception as error:
        public = {
            "source_path_hash": source_hash(source_relative),
            "status": "error",
            "output_relpath": "",
            "reason": f"{type(error).__name__}: {error}",
        }
        private = {
            "source_relpath": str(source_relative),
            "patient_pseudonym": patient_id,
            "output_relpath": "",
            "status": "error",
            "reason": repr(error),
        }
        return public, private, None


def write_csv(path: Path, rows: list[dict], mode: int | None = None) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if mode is not None:
        os.chmod(path, mode)


def make_contact_sheet(paths: list[Path], output: Path) -> None:
    selected = [Path(path) for path in paths[:80]]
    if not selected:
        return
    tile_width, tile_height, columns = 240, 190, 5
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new(
        "RGB", (columns * tile_width, rows * tile_height), "white"
    )
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(selected):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((tile_width - 10, tile_height - 28), Image.LANCZOS)
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height
        sheet.paste(image, (x + (tile_width - image.width) // 2, y + 22))
        draw.text((x + 5, y + 4), f"case {index + 1}", fill="black")
    sheet.save(output, quality=92)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    secret_dir = args.secret_dir.resolve()
    if input_root == output_root or input_root in output_root.parents:
        raise RuntimeError("Output must not be the input directory or its child")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_root}")

    key = load_reused_key(args.reuse_key.resolve(), secret_dir)
    all_paths = collect_images(input_root)
    selected_paths = select_pilot(
        all_paths, args.pilot_per_layout, args.max_layouts
    )
    output_root.mkdir(parents=True, exist_ok=True)

    counters: Counter[tuple[str, str, str]] = Counter()
    tasks = []
    for source_path in selected_paths:
        split, class_name, patient_name = infer_structure(input_root, source_path)
        patient_id = pseudonym(key, f"{class_name}/{patient_name}")
        counter_key = (split, class_name, patient_id)
        counters[counter_key] += 1
        output_relative = (
            Path(split)
            / class_name
            / patient_id
            / f"frame_{counters[counter_key]:06d}.jpg"
        )
        tasks.append(
            (
                source_path,
                source_path.relative_to(input_root),
                output_root / output_relative,
                output_relative,
                patient_id,
                args.top_redact_frac,
                args.jpeg_quality,
            )
        )

    public_rows: list[dict] = []
    private_rows: list[dict] = []
    written_paths: list[str] = []
    status_counts: Counter[str] = Counter()
    split_class_counts: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, (public, private, output_path) in enumerate(
            executor.map(process_task, tasks), start=1
        ):
            public_rows.append(public)
            private_rows.append(private)
            status_counts[public["status"]] += 1
            if output_path:
                written_paths.append(output_path)
                parts = Path(public["output_relpath"]).parts
                split_class_counts[f"{parts[0]}/{parts[1]}"] += 1
            if index % 1000 == 0 or index == len(tasks):
                print(
                    f"processed={index}/{len(tasks)} status={dict(status_counts)}",
                    flush=True,
                )

    write_csv(output_root / "deidentification_audit.csv", public_rows)
    write_csv(
        secret_dir / "private_path_mapping.csv", private_rows, mode=0o600
    )
    make_contact_sheet(written_paths, output_root / "deidentified_contact_sheet.jpg")

    report = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "source_image_count": len(all_paths),
        "selected_image_count": len(selected_paths),
        "status_counts": dict(status_counts),
        "written_split_class_counts": dict(sorted(split_class_counts.items())),
        "top_redact_frac": args.top_redact_frac,
        "jpeg_quality": args.jpeg_quality,
        "workers": args.workers,
        "pilot_per_layout": args.pilot_per_layout,
        "max_layouts": args.max_layouts,
        "source_modified": False,
        "all_source_frames_preserved": status_counts.get("error", 0) == 0,
        "patient_split_preserved": True,
        "filenames_pseudonymized": True,
        "metadata_reencoded": True,
        "non_image_sidecars_copied": False,
        "external_validation_used": False,
    }
    (output_root / "deidentification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
