#!/usr/bin/env python3
"""Build a leakage-controlled patient-level split from raw class folders.

The source layout is class/patient/frame. Patients connected by identical
image bytes are kept in one split. Components with conflicting class labels
are excluded and written to a manual-review manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


CLASSES = ("normal717", "simple718", "complex702")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Patient:
    node: tuple[str, str]
    class_name: str
    patient_id: str
    source_dir: Path
    images: tuple[Path, ...]


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--train-ratio", type=float, default=0.60)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_patients(source_dir: Path) -> list[Patient]:
    patients = []
    seen_ids = {}
    for class_name in CLASSES:
        class_dir = source_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for patient_dir in sorted(
            p for p in class_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ):
            images = tuple(sorted(
                p for p in patient_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            ))
            if not images:
                raise RuntimeError(f"Patient has no images: {patient_dir}")
            node = (class_name, patient_dir.name)
            if patient_dir.name in seen_ids:
                raise RuntimeError(
                    "Patient folder name is reused across classes: "
                    f"{patient_dir.name}"
                )
            seen_ids[patient_dir.name] = node
            patients.append(Patient(node, class_name, patient_dir.name, patient_dir, images))
    return patients


def build_components(patients: list[Patient]):
    by_node = {patient.node: patient for patient in patients}
    union_find = UnionFind(by_node)
    digest_nodes = defaultdict(set)
    digest_paths = defaultdict(list)
    print("Hashing raw images for duplicate grouping...", flush=True)
    total = sum(len(patient.images) for patient in patients)
    done = 0
    for patient in patients:
        for image in patient.images:
            digest = sha256_file(image)
            digest_nodes[digest].add(patient.node)
            digest_paths[digest].append(str(image))
            done += 1
            if done % 5000 == 0 or done == total:
                print(f"hashed={done}/{total}", flush=True)
    for nodes in digest_nodes.values():
        nodes = sorted(nodes)
        for node in nodes[1:]:
            union_find.union(nodes[0], node)
    components = defaultdict(list)
    for node in by_node:
        components[union_find.find(node)].append(by_node[node])
    records = []
    for index, group in enumerate(
        sorted(components.values(), key=lambda values: min(p.node for p in values)),
        start=1,
    ):
        digests = [digest for digest, nodes in digest_nodes.items()
                   if any(patient.node in nodes for patient in group)]
        records.append({
            "component_id": f"C{index:04d}",
            "patients": sorted(group, key=lambda patient: patient.node),
            "labels": sorted({patient.class_name for patient in group}),
            "digest_count": len(digests),
            "duplicate_digest_count": sum(len(digest_nodes[d]) > 1 for d in digests),
        })
    return records, digest_nodes, digest_paths


def target_counts(total: int, ratios: list[float]) -> list[int]:
    raw = [total * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    for index in sorted(range(3), key=lambda i: -(raw[i] - counts[i]))[:total - sum(counts)]:
        counts[index] += 1
    return counts


def assign_components(records, seed: int, ratios: list[float]):
    rng = random.Random(seed)
    assignments = {}
    by_class = defaultdict(list)
    for record in records:
        if len(record["labels"]) == 1:
            by_class[record["labels"][0]].append(record)
    split_index = {name: index for index, name in enumerate(SPLITS)}
    for class_name in CLASSES:
        groups = list(by_class[class_name])
        rng.shuffle(groups)
        groups.sort(key=lambda record: -len(record["patients"]))
        targets = target_counts(sum(len(r["patients"]) for r in groups), ratios)
        assigned = [0, 0, 0]
        for record in groups:
            remaining = [targets[i] - assigned[i] for i in range(3)]
            best = max(range(3), key=lambda i: (remaining[i], -i))
            assignments[record["component_id"]] = SPLITS[best]
            assigned[best] += len(record["patients"])
    return assignments


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def materialize(records, assignments, output_dir: Path, link_mode: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        split = assignments.get(record["component_id"])
        if split is None:
            continue
        for patient in record["patients"]:
            target_patient = output_dir / split / patient.class_name / patient.patient_id
            for source in patient.images:
                relative = source.relative_to(patient.source_dir)
                destination = target_patient / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if link_mode == "hardlink":
                    os.link(source, destination)
                else:
                    shutil.copy2(source, destination)
            rows.append({
                "component_id": record["component_id"],
                "split": split,
                "class_name": patient.class_name,
                "patient_id": patient.patient_id,
                "source_dir": str(patient.source_dir),
                "frame_count": len(patient.images),
            })
    return rows


def validate_output(output_dir: Path):
    seen = {}
    counts = Counter()
    patient_counts = Counter()
    for split in SPLITS:
        for class_name in CLASSES:
            class_dir = output_dir / split / class_name
            patients = [p for p in class_dir.iterdir() if p.is_dir()] if class_dir.is_dir() else []
            patient_counts[f"{split}/{class_name}"] = len(patients)
            for patient in patients:
                images = [p for p in patient.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS]
                counts[f"{split}/{class_name}"] += len(images)
                key = patient.name
                if key in seen and seen[key] != split:
                    raise RuntimeError(f"Output patient leakage: {key}")
                seen[key] = split
    return counts, patient_counts


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    if output_dir == source_dir or source_dir in output_dir.parents:
        raise RuntimeError("Output must not be the source directory or its child")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {output_dir}")
    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    if any(value <= 0 for value in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must be positive and sum to 1")

    patients = collect_patients(source_dir)
    records, digest_nodes, digest_paths = build_components(patients)
    assignments = assign_components(records, args.seed, ratios)
    conflict_records = [record for record in records if record["component_id"] not in assignments]
    manifest_rows = materialize(records, assignments, output_dir, args.link_mode)
    counts, patient_counts = validate_output(output_dir)

    conflict_rows = []
    for record in conflict_records:
        conflict_rows.append({
            "component_id": record["component_id"],
            "labels": ",".join(record["labels"]),
            "patient_ids": ",".join(p.patient_id for p in record["patients"]),
            "patient_count": len(record["patients"]),
            "duplicate_digest_count": record["duplicate_digest_count"],
            "source_dirs": " | ".join(str(p.source_dir) for p in record["patients"]),
        })
    write_csv(output_dir / "split_manifest.csv", manifest_rows)
    write_csv(output_dir / "conflicting_components_for_review.csv", conflict_rows)
    all_duplicate_digests = sum(
        1 for nodes in digest_nodes.values() if len(nodes) > 1
    )
    report = {
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "ratios": dict(zip(SPLITS, ratios)),
        "link_mode": args.link_mode,
        "source_patients": len(patients),
        "source_frames": sum(len(p.images) for p in patients),
        "duplicate_image_hashes_across_patients": all_duplicate_digests,
        "connected_components": len(records),
        "conflicting_components_excluded": len(conflict_records),
        "retained_patients": len(manifest_rows),
        "retained_frames": sum(row["frame_count"] for row in manifest_rows),
        "output_patient_counts": dict(sorted(patient_counts.items())),
        "output_frame_counts": dict(sorted(counts.items())),
        "cross_split_patient_leakage": False,
        "source_modified": False,
        "manual_label_review_required": bool(conflict_records),
        "note": "Hardlinks reference the immutable source; run de-identification before training.",
    }
    (output_dir / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
