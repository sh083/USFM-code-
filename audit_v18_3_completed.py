"""Audit existing validation artifacts without training or opening test images."""
import csv
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "v18_3_audit"
OUT.mkdir(exist_ok=True)
reports = {}
review = []
for mode in ("mean", "attention"):
    run = BASE / "checkpoints" / f"heart_v18_3_fullframe_{mode}_seed42"
    development = json.loads((run / "development_validation_only_report.json").read_text())["42"]
    fusion = json.loads((run / "seed_42/validation_fusion_selection.json").read_text())
    config = json.loads((run / "config.json").read_text())
    same = next(c["metrics"] for c in fusion["candidates"]
                if c["fusion_weight"] == config["hierarchical_fusion_weight"])
    original = development["checkpoint_validation_patient_metrics"]
    groups = {}
    with (run / "validation_frame_weights_seed_42.csv").open() as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row["patient_id"], []).append(row)
    stats = []
    for number, (pid, rows) in enumerate(sorted(groups.items()), 1):
        weights = np.array([float(r["weight"]) for r in rows])
        weights /= weights.sum()
        n = len(weights)
        stats.append({"review_id": f"{mode}_{number:04d}", "patient_id": pid,
                      "frames": n,
                      "normalized_entropy": float(-(weights * np.log(weights.clip(1e-15))).sum() / np.log(n)) if n > 1 else 1.0,
                      "effective_frame_fraction": float(1 / (weights @ weights) / n),
                      "max_vs_uniform": float(weights.max() * n)})
        if mode == "attention":
            for rank, index in enumerate(np.argsort(-weights)[:4], 1):
                review.append({"review_id": f"{mode}_{number:04d}", "patient_id": pid,
                    "label": rows[index]["label"], "rank": rank,
                    "weight": float(weights[index]), "frame_path": rows[index]["frame_path"],
                    "cardiac_view": "", "diagnostic_abnormality_visible": "",
                    "text_or_measurement_dominates": "", "clinician_notes": ""})
    with (OUT / f"{mode}_attention_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader(); writer.writerows(stats)
    history = list(csv.DictReader((run / "seed_42/history.csv").open()))
    reports[mode] = {"training_fusion_weight": config["hierarchical_fusion_weight"],
        "final_fusion_weight": fusion["selected_fusion_weight"],
        "same_weight_confusion_matches": same["confusion_matrix"] == original["confusion_matrix"],
        "same_weight_f1_difference": same["macro_f1"] - original["macro_f1"],
        "best_epoch": development["best_epoch"],
        "history_first": history[0], "history_last": history[-1],
        "attention_medians": {k: float(np.median([r[k] for r in stats]))
            for k in ("normalized_entropy", "effective_frame_fraction", "max_vs_uniform")}}
with (OUT / "clinician_top4_review.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(review[0]))
    writer.writeheader(); writer.writerows(review)
(OUT / "audit_report.json").write_text(json.dumps(reports, indent=2))
print(json.dumps(reports, indent=2))
print("Local-only clinician review manifest:", OUT / "clinician_top4_review.csv")
