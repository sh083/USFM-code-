#!/usr/bin/env python3
"""Create a deterministic, stratified clinician QA manifest."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


REVIEW_FIELDS = (
    "sample_group",
    "relative_path",
    "split",
    "class_dir",
    "patient_id",
    "quality_status",
    "quality_reason",
    "clinician_decision",
    "modality",
    "cardiac_view",
    "diagnostic_quality",
    "exclusion_reason",
    "reviewer_id",
    "review_date",
    "notes",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--per_group", type=int, default=300)
    return parser.parse_args()


def stratified_sample(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        strata[(row["split"], row["class_dir"])].append(row)
    keys = sorted(strata)
    selected: list[dict] = []
    base, remainder = divmod(count, len(keys))
    for index, key in enumerate(keys):
        candidates = sorted(strata[key], key=lambda row: row["relative_path"])
        quota = min(len(candidates), base + (1 if index < remainder else 0))
        selected.extend(rng.sample(candidates, quota))
    if len(selected) < count:
        chosen = {row["relative_path"] for row in selected}
        remaining = [row for row in rows if row["relative_path"] not in chosen]
        selected.extend(rng.sample(remaining, min(count - len(selected), len(remaining))))
    return selected


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    output_path = Path(args.output).resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_path}")
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    rng = random.Random(args.seed)
    groups = {
        "included_written": [row for row in rows if row["quality_status"] == "written"],
        "included_multiwindow": [
            row for row in rows if row["quality_status"] == "review_multiwindow"
        ],
        "excluded_non_2d": [
            row for row in rows if row["quality_status"] == "review_non_2d"
        ],
    }

    selected: list[dict] = []
    for group_name, candidates in groups.items():
        for row in stratified_sample(candidates, args.per_group, rng):
            selected.append({"sample_group": group_name, **row})
    for row in rows:
        if row["quality_status"] == "review_low_confidence":
            selected.append({"sample_group": "excluded_low_confidence_all", **row})

    selected.sort(key=lambda row: (row["sample_group"], row["relative_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "sample_group": row["sample_group"],
                    "relative_path": row["relative_path"],
                    "split": row["split"],
                    "class_dir": row["class_dir"],
                    "patient_id": row["patient_id"],
                    "quality_status": row["quality_status"],
                    "quality_reason": row["quality_reason"],
                    "clinician_decision": "",
                    "modality": "",
                    "cardiac_view": "",
                    "diagnostic_quality": "",
                    "exclusion_reason": "",
                    "reviewer_id": "",
                    "review_date": "",
                    "notes": "",
                }
            )
    print(f"Created {output_path} with {len(selected)} review rows")


if __name__ == "__main__":
    main()
