#!/usr/bin/env python3
"""Build an auditable top-only 2D/color fetal-echo dataset.

The source top-only dataset is never modified. Frames accepted by the prior
full-fan quality audit are hard-linked into a new dataset while all included
and excluded frames remain traceable in CSV manifests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


EXPECTED_STATUSES = {
    "written",
    "review_non_2d",
    "review_multiwindow",
    "review_low_confidence",
}
CLASS_NAMES = ("normal717", "simple718", "complex702")
SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = (
    "source_path_hash",
    "relative_path",
    "split",
    "class_dir",
    "patient_id",
    "quality_status",
    "quality_reason",
    "included_primary",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source_root",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_top_only_all_frames_v1"
        ),
    )
    parser.add_argument(
        "--top_audit_csv",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_top_only_all_frames_v1/"
            "deidentification_audit.csv"
        ),
    )
    parser.add_argument(
        "--quality_audit_csv",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_full_fan_v4/deidentification_audit.csv"
        ),
    )
    parser.add_argument(
        "--output_root",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_top_only_2d_color_quality_v1"
        ),
    )
    parser.add_argument(
        "--include_statuses",
        default="written",
        help=(
            "Comma-separated quality-audit statuses to include. For an "
            "anatomy-frame dataset that retains usable multiwindow 2D/color "
            "frames, use: written,review_multiwindow"
        ),
    )
    parser.add_argument("--contact_sheet_per_group", type=int, default=4)
    return parser.parse_args()


def read_unique_csv(path: Path, key: str) -> tuple[list[dict], dict[str, dict]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    mapping: dict[str, dict] = {}
    for row in rows:
        value = row.get(key, "")
        if not value:
            raise RuntimeError(f"Missing {key} in {path}")
        if value in mapping:
            raise RuntimeError(f"Duplicate {key}={value} in {path}")
        mapping[value] = row
    return rows, mapping


def parse_relative_path(relative_path: str) -> tuple[str, str, str]:
    parts = Path(relative_path).parts
    if len(parts) < 4:
        raise RuntimeError(f"Unexpected image path: {relative_path}")
    split, class_dir, patient_id = parts[:3]
    if split not in SPLITS or class_dir not in CLASS_NAMES:
        raise RuntimeError(f"Unexpected split/class path: {relative_path}")
    return split, class_dir, patient_id


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def distribution(values: list[int]) -> dict:
    if not values:
        return {"min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "min": int(ordered[0]),
        "p25": float(percentile(0.25)),
        "median": float(statistics.median(ordered)),
        "p75": float(percentile(0.75)),
        "max": int(ordered[-1]),
    }


def image_thumbnail(path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    return ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)


def make_contact_sheet(
    rows: list[dict],
    source_root: Path,
    output_path: Path,
    group_key,
    per_group: int,
    seed: int = 3407,
) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[group_key(row)].append(row)
    rng = random.Random(seed)
    selected: list[tuple[str, dict]] = []
    for group in sorted(grouped):
        candidates = sorted(grouped[group], key=lambda item: item["relative_path"])
        for row in rng.sample(candidates, min(per_group, len(candidates))):
            selected.append((group, row))

    columns = 4
    tile_width, tile_height = 320, 245
    label_height = 34
    rows_count = max(1, (len(selected) + columns - 1) // columns)
    sheet = Image.new(
        "RGB", (columns * tile_width, rows_count * (tile_height + label_height)), "white"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (group, row) in enumerate(selected):
        column, grid_row = index % columns, index // columns
        x, y = column * tile_width, grid_row * (tile_height + label_height)
        thumbnail = image_thumbnail(source_root / row["relative_path"], (tile_width, tile_height))
        offset_x = x + (tile_width - thumbnail.width) // 2
        offset_y = y + label_height + (tile_height - thumbnail.height) // 2
        sheet.paste(thumbnail, (offset_x, offset_y))
        label = f"{group} | {row['patient_id']}"
        draw.text((x + 4, y + 4), label[:52], fill="black", font=font)
    sheet.save(output_path, quality=92, subsampling=0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    top_audit_path = Path(args.top_audit_csv).resolve()
    quality_audit_path = Path(args.quality_audit_csv).resolve()
    output_root = Path(args.output_root).resolve()
    staging_root = output_root.with_name(output_root.name + ".building")
    include_statuses = {
        value.strip() for value in args.include_statuses.split(",") if value.strip()
    }
    if not include_statuses:
        raise ValueError("--include_statuses must contain at least one status")
    unknown_statuses = include_statuses - EXPECTED_STATUSES
    if unknown_statuses:
        raise ValueError(f"Unknown --include_statuses: {sorted(unknown_statuses)}")

    for path in (source_root, top_audit_path, quality_audit_path):
        if not path.exists():
            raise FileNotFoundError(path)
    if output_root.exists() or staging_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output/staging path: {output_root}"
        )

    top_rows, top_by_hash = read_unique_csv(top_audit_path, "source_path_hash")
    quality_rows, quality_by_hash = read_unique_csv(
        quality_audit_path, "source_path_hash"
    )
    if set(top_by_hash) != set(quality_by_hash):
        missing_quality = sorted(set(top_by_hash) - set(quality_by_hash))
        missing_top = sorted(set(quality_by_hash) - set(top_by_hash))
        raise RuntimeError(
            "Audit hash sets differ: "
            f"missing_quality={missing_quality[:5]}, missing_top={missing_top[:5]}"
        )

    manifest: list[dict] = []
    for source_hash, top_row in top_by_hash.items():
        relative_path = top_row["output_relpath"]
        split, class_dir, patient_id = parse_relative_path(relative_path)
        quality_row = quality_by_hash[source_hash]
        status = quality_row["status"]
        if status not in EXPECTED_STATUSES:
            raise RuntimeError(f"Unexpected quality status: {status}")
        manifest.append(
            {
                "source_path_hash": source_hash,
                "relative_path": relative_path,
                "split": split,
                "class_dir": class_dir,
                "patient_id": patient_id,
                "quality_status": status,
                "quality_reason": quality_row.get("reason", ""),
                "included_primary": "1" if status in include_statuses else "0",
            }
        )
    manifest.sort(key=lambda row: row["relative_path"])
    included = [row for row in manifest if row["included_primary"] == "1"]
    excluded = [row for row in manifest if row["included_primary"] == "0"]

    staging_root.mkdir(parents=True)
    try:
        for row in included:
            source_path = source_root / row["relative_path"]
            destination = staging_root / row["relative_path"]
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source_path, destination)
            if os.stat(source_path).st_ino != os.stat(destination).st_ino:
                raise RuntimeError(f"Hard-link verification failed: {destination}")

        write_manifest(staging_root / "frame_manifest_all.csv", manifest)
        write_manifest(staging_root / "frame_manifest_included.csv", included)
        write_manifest(staging_root / "frame_manifest_excluded.csv", excluded)

        status_counts = Counter(row["quality_status"] for row in manifest)
        included_split_class = Counter(
            (row["split"], row["class_dir"]) for row in included
        )
        source_split_class = Counter(
            (row["split"], row["class_dir"]) for row in manifest
        )
        patient_frames: dict[tuple[str, str, str], int] = Counter(
            (row["split"], row["class_dir"], row["patient_id"])
            for row in included
        )
        source_patients = {
            (row["split"], row["class_dir"], row["patient_id"])
            for row in manifest
        }
        included_patients = set(patient_frames)
        patients_lost = sorted(source_patients - included_patients)
        if patients_lost:
            raise RuntimeError(f"Patients lost after filtering: {patients_lost[:10]}")

        patient_sets = {
            split: {patient for s, _, patient in included_patients if s == split}
            for split in SPLITS
        }
        overlap = {
            "train_val": sorted(patient_sets["train"] & patient_sets["val"]),
            "train_test": sorted(patient_sets["train"] & patient_sets["test"]),
            "val_test": sorted(patient_sets["val"] & patient_sets["test"]),
        }
        if any(overlap.values()):
            raise RuntimeError(f"Patient leakage after filtering: {overlap}")

        split_class_report = {}
        for split in SPLITS:
            split_class_report[split] = {}
            for class_dir in CLASS_NAMES:
                key = (split, class_dir)
                source_count = source_split_class[key]
                accepted_count = included_split_class[key]
                frame_counts = [
                    count
                    for (s, c, _), count in patient_frames.items()
                    if s == split and c == class_dir
                ]
                split_class_report[split][class_dir] = {
                    "source_frames": source_count,
                    "included_frames": accepted_count,
                    "excluded_frames": source_count - accepted_count,
                    "retention_fraction": accepted_count / source_count,
                    "patients": len(frame_counts),
                    "frames_per_patient": distribution(frame_counts),
                }

        report = {
            "dataset_name": output_root.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "intended_primary_use": (
                "Patient-level fetal echocardiography classification using "
                "automatically screened 2D/color Doppler anatomy frames"
            ),
            "source_root": str(source_root),
            "source_top_audit": str(top_audit_path),
            "source_quality_audit": str(quality_audit_path),
            "source_top_audit_sha256": sha256_file(top_audit_path),
            "source_quality_audit_sha256": sha256_file(quality_audit_path),
            "link_type": "hardlink",
            "selection_rule": (
                "quality_status in " + ",".join(sorted(include_statuses))
            ),
            "included_statuses": sorted(include_statuses),
            "source_frames": len(manifest),
            "included_frames": len(included),
            "excluded_frames": len(excluded),
            "retention_fraction": len(included) / len(manifest),
            "status_counts": dict(sorted(status_counts.items())),
            "patients_lost": patients_lost,
            "patient_overlap": overlap,
            "split_class": split_class_report,
            "limitations": [
                "Quality labels are automated heuristics and require clinician QA.",
                "Included review_multiwindow frames require targeted clinician QA.",
                "Some device annotations remain visible outside the anatomy field.",
                "Near-duplicate frame leakage is not assessed by this builder.",
                "All excluded frames remain available only in the untouched source dataset.",
            ],
        }
        with (staging_root / "quality_filter_report.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(report, handle, indent=2, ensure_ascii=True)

        make_contact_sheet(
            included,
            source_root,
            staging_root / "qa_included_contact_sheet.jpg",
            group_key=lambda row: f"{row['split']}/{row['class_dir']}",
            per_group=args.contact_sheet_per_group,
        )
        make_contact_sheet(
            excluded,
            source_root,
            staging_root / "qa_excluded_contact_sheet.jpg",
            group_key=lambda row: row["quality_status"],
            per_group=max(8, args.contact_sheet_per_group),
        )

        os.replace(staging_root, output_root)
    except Exception:
        # The source data are untouched. Preserve the staging tree for diagnosis.
        raise

    print(json.dumps(report, indent=2), flush=True)
    print(f"Created: {output_root}", flush=True)


if __name__ == "__main__":
    main()
