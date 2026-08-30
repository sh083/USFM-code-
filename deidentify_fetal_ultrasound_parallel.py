#!/usr/bin/env python3
"""Parallel full-dataset runner for deidentify_fetal_ultrasound.py."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

import deidentify_fetal_ultrasound as deid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--secret-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top-redact-frac", type=float, default=0.13)
    parser.add_argument("--left-bound-frac", type=float, default=0.10)
    parser.add_argument("--right-bound-frac", type=float, default=0.76)
    parser.add_argument("--bottom-bound-frac", type=float, default=0.88)
    parser.add_argument("--min-confidence", type=float, default=0.58)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--preserve-full-fan", action="store_true")
    return parser.parse_args()


def process_task(task: tuple) -> tuple[dict, dict, str | None]:
    (
        source_path,
        rel,
        output_root,
        split,
        class_name,
        patient_id,
        frame_no,
        cfg,
    ) = task
    public_base = {
        "source_path_hash": deid.safe_rel_hash(rel),
        "output_relpath": "",
        "confidence": 0.0,
    }
    private_base = {
        "source_relpath": str(rel),
        "patient_pseudonym": patient_id,
        "output_relpath": "",
        "confidence": 0.0,
    }
    try:
        bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2_imread_failed")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        is_spectral, spectral = deid.detect_spectral_or_mmode(
            rgb,
            cfg["left_bound_frac"],
            cfg["right_bound_frac"],
            cfg["bottom_bound_frac"],
        )
        if is_spectral:
            public = {
                **public_base,
                "status": "review_non_2d",
                "reason": "spectral_or_mmode_detected",
                **spectral,
            }
            private = {
                **private_base,
                "status": "review_non_2d",
                "reason": "spectral_or_mmode_detected",
            }
            return public, private, None

        is_multi, multi = deid.detect_multiwindow(
            rgb,
            cfg["top_redact_frac"],
            cfg["left_bound_frac"],
            cfg["right_bound_frac"],
            cfg["bottom_bound_frac"],
        )
        if is_multi:
            public = {
                **public_base,
                "status": "review_multiwindow",
                "reason": "multiple_imaging_fields_detected",
                **spectral,
                **multi,
            }
            private = {
                **private_base,
                "status": "review_multiwindow",
                "reason": "multiple_imaging_fields_detected",
            }
            return public, private, None

        cropped, box, confidence, details = deid.detect_main_field(
            rgb,
            cfg["top_redact_frac"],
            cfg["left_bound_frac"],
            cfg["right_bound_frac"],
            cfg["bottom_bound_frac"],
            cfg["preserve_full_fan"],
        )
        if cropped is None or confidence < cfg["min_confidence"]:
            public = {
                **public_base,
                "status": "review_low_confidence",
                "confidence": round(float(confidence), 6),
                **details,
                **spectral,
                **multi,
            }
            private = {
                **private_base,
                "status": "review_low_confidence",
                "confidence": round(float(confidence), 6),
            }
            return public, private, None

        out_rel = Path(split) / class_name / patient_id / f"frame_{frame_no:06d}.jpg"
        out_path = output_root / out_rel
        deid.save_rgb_jpeg(cropped, out_path, cfg["jpeg_quality"])
        public = {
            **public_base,
            "status": "written",
            "confidence": round(float(confidence), 6),
            "output_relpath": str(out_rel),
            "crop_box": list(box) if box else None,
            "output_width": int(cropped.shape[1]),
            "output_height": int(cropped.shape[0]),
            **details,
            **spectral,
            **multi,
        }
        private = {
            **private_base,
            "status": "written",
            "confidence": round(float(confidence), 6),
            "output_relpath": str(out_rel),
        }
        return public, private, str(out_path)
    except Exception as exc:
        public = {
            **public_base,
            "status": "error",
            "reason": type(exc).__name__,
        }
        private = {
            **private_base,
            "status": "error",
            "reason": repr(exc),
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


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    secret_dir = args.secret_dir.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    key = deid.ensure_secret_key(secret_dir)
    paths = deid.collect_images(input_root)

    cfg = {
        "top_redact_frac": args.top_redact_frac,
        "left_bound_frac": args.left_bound_frac,
        "right_bound_frac": args.right_bound_frac,
        "bottom_bound_frac": args.bottom_bound_frac,
        "min_confidence": args.min_confidence,
        "jpeg_quality": args.jpeg_quality,
        "preserve_full_fan": bool(args.preserve_full_fan),
    }
    counters: Counter[tuple[str, str, str]] = Counter()
    tasks = []
    for source_path in paths:
        rel = source_path.relative_to(input_root)
        split, class_name, patient_name = deid.infer_structure(input_root, source_path)
        patient_id = deid.pseudonym(key, f"{class_name}/{patient_name}", "P")
        counter_key = (split, class_name, patient_id)
        counters[counter_key] += 1
        tasks.append(
            (
                source_path,
                rel,
                output_root,
                split,
                class_name,
                patient_id,
                counters[counter_key],
                cfg,
            )
        )

    cv2.setNumThreads(1)
    public_rows: list[dict] = []
    private_rows: list[dict] = []
    written_paths: list[Path] = []
    status_counts = Counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for index, (public, private, written) in enumerate(
            executor.map(process_task, tasks), start=1
        ):
            public_rows.append(public)
            private_rows.append(private)
            status_counts[public["status"]] += 1
            if written and len(written_paths) < 80:
                written_paths.append(Path(written))
            if index % 1000 == 0 or index == len(tasks):
                print(
                    f"processed={index}/{len(tasks)} status={dict(status_counts)}",
                    flush=True,
                )

    write_csv(output_root / "deidentification_audit.csv", public_rows)
    private_csv = secret_dir / "private_path_mapping.csv"
    write_csv(private_csv, private_rows, mode=0o600)
    deid.make_contact_sheet(
        written_paths, output_root / "deidentified_contact_sheet.jpg"
    )

    split_class_counts = Counter()
    for row in public_rows:
        if row["status"] == "written":
            parts = Path(row["output_relpath"]).parts
            split_class_counts[f"{parts[0]}/{parts[1]}"] += 1
    report = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "source_image_count": len(paths),
        "status_counts": dict(status_counts),
        "written_split_class_counts": dict(sorted(split_class_counts.items())),
        "workers": args.workers,
        **cfg,
        "source_modified": False,
        "filenames_pseudonymized": True,
        "metadata_reencoded": True,
        "preserve_full_fan": bool(args.preserve_full_fan),
        "non_image_sidecars_copied": False,
    }
    (output_root / "deidentification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
