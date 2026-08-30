#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper-level analysis for V13-REPRO-CLEAN.

Inputs:
  checkpoints/heart_3class_v13_repro_clean_YYYYMMDD_HHMMSS/
    - val_predictions.npz
    - test_predictions.npz
    - val_selected_strategy.json
    - test_results.json

Outputs:
  paper_analysis/
    - metrics_summary.json
    - metrics_summary.csv
    - bootstrap_ci.json
    - bootstrap_ci.csv
    - patient_predictions_default.csv
    - patient_predictions_val_strategy.csv
    - hard_cases_val_strategy.csv
    - confusion_matrix_default.csv
    - confusion_matrix_val_strategy.csv

This script performs patient-level aggregation, applies the validation-selected
strategy to the test set, and estimates 95% bootstrap confidence intervals.
It does not train or tune on the test set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


CLASS_NAMES = ["Normal", "Simple", "Complex"]


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def load_npz(path: str):
    data = np.load(path, allow_pickle=True)
    labels = np.asarray(data["true_labels"], dtype=np.int64)
    probs = normalize_probs(np.asarray(data["ensemble_probs"], dtype=np.float64))
    pids = np.asarray(data["patient_ids"], dtype=object).astype(str)
    return labels, probs, pids


def aggregate_patient(labels, probs, patient_ids, strategy="mean", class_bias=None,
                      top_k_ratio=0.33, confidence_power=2.0,
                      softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_data[str(pid)]["labels"].append(int(y))
        patient_data[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    out_pids, y_true, agg_probs = [], [], []
    for pid in sorted(patient_data.keys()):
        item = patient_data[pid]
        frame_probs = normalize_probs(np.stack(item["probs"], axis=0))
        n_frames = len(frame_probs)
        true_label = Counter(item["labels"]).most_common(1)[0][0]

        if strategy == "mean":
            p = frame_probs.mean(axis=0)
        elif strategy == "confidence_weighted":
            conf = np.max(frame_probs, axis=1)
            weights = np.power(conf, confidence_power)
            weights = weights / max(weights.sum(), 1e-12)
            p = np.sum(frame_probs * weights[:, None], axis=0)
        elif strategy == "top_k":
            # Match the V13 before-debug implementation exactly.
            k = max(3, int(n_frames * float(top_k_ratio)))
            conf = np.max(frame_probs, axis=1)
            idx = np.argsort(conf)[-k:]
            p = frame_probs[idx].mean(axis=0)
        elif strategy == "softmax_weighted":
            conf = np.max(frame_probs, axis=1)
            temp = max(float(softmax_temperature), 1e-8)
            w = np.exp((conf - conf.max()) / temp)
            w = w / max(w.sum(), 1e-12)
            p = np.sum(frame_probs * w[:, None], axis=0)
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        if class_bias is not None:
            p = p * np.asarray(class_bias, dtype=np.float64)
        p = normalize_probs(np.asarray([p]))[0]

        out_pids.append(pid)
        y_true.append(true_label)
        agg_probs.append(p)

    return np.asarray(out_pids, dtype=object), np.asarray(y_true, dtype=np.int64), normalize_probs(np.asarray(agg_probs))


def compute_metrics(y_true, probs):
    probs = normalize_probs(probs)
    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1_per, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    try:
        auc_macro = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
        auc_per = [
            roc_auc_score((y_true == c).astype(int), probs[:, c])
            for c in range(3)
        ]
    except Exception:
        auc_macro = float("nan")
        auc_per = [float("nan")] * 3

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auc": float(auc_macro),
        "precision": precision.astype(float).tolist(),
        "recall": recall.astype(float).tolist(),
        "f1_per_class": f1_per.astype(float).tolist(),
        "auc_per_class": [float(x) for x in auc_per],
        "support": support.astype(int).tolist(),
        "confusion_matrix": cm.astype(int).tolist(),
    }


def bootstrap_ci(y_true, probs, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = normalize_probs(np.asarray(probs, dtype=np.float64))
    n = len(y_true)
    rows = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        # AUC needs at least two classes and ideally all three in multiclass.
        if len(np.unique(y_true[idx])) < 3:
            continue
        m = compute_metrics(y_true[idx], probs[idx])
        row = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_auc": m["macro_auc"],
        }
        for c, name in enumerate(CLASS_NAMES):
            row[f"recall_{name}"] = m["recall"][c]
            row[f"precision_{name}"] = m["precision"][c]
            row[f"f1_{name}"] = m["f1_per_class"][c]
            row[f"auc_{name}"] = m["auc_per_class"][c]
        rows.append(row)

    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        out[k] = {
            "mean": float(np.mean(vals)),
            "lower": float(np.percentile(vals, 2.5)),
            "upper": float(np.percentile(vals, 97.5)),
            "n": int(len(vals)),
        }
    return out


def write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def metrics_to_rows(name, metrics):
    rows = [{
        "setting": name,
        "class": "macro",
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_auc": metrics["macro_auc"],
        "recall": "",
        "precision": "",
        "f1": "",
        "auc": "",
        "support": sum(metrics["support"]),
    }]
    for c, cls in enumerate(CLASS_NAMES):
        rows.append({
            "setting": name,
            "class": cls,
            "accuracy": "",
            "macro_f1": "",
            "macro_auc": "",
            "recall": metrics["recall"][c],
            "precision": metrics["precision"][c],
            "f1": metrics["f1_per_class"][c],
            "auc": metrics["auc_per_class"][c],
            "support": metrics["support"][c],
        })
    return rows


def patient_rows(pids, y_true, probs):
    preds = np.argmax(probs, axis=1)
    rows = []
    for pid, y, pred, p in zip(pids, y_true, preds, probs):
        rows.append({
            "patient_id": str(pid),
            "true_label": int(y),
            "true_class": CLASS_NAMES[int(y)],
            "pred_label": int(pred),
            "pred_class": CLASS_NAMES[int(pred)],
            "correct": int(int(y) == int(pred)),
            "p_normal": float(p[0]),
            "p_simple": float(p[1]),
            "p_complex": float(p[2]),
            "confidence": float(np.max(p)),
            "margin": float(np.sort(p)[-1] - np.sort(p)[-2]),
        })
    return rows


def write_confusion_csv(path, cm):
    rows = []
    for i, true_name in enumerate(CLASS_NAMES):
        row = {"true_class": true_name}
        for j, pred_name in enumerate(CLASS_NAMES):
            row[f"pred_{pred_name}"] = int(cm[i][j])
        rows.append(row)
    write_csv(path, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result_dir = args.result_dir
    out_dir = os.path.join(result_dir, "paper_analysis")
    os.makedirs(out_dir, exist_ok=True)

    test_labels, test_probs, test_pids = load_npz(os.path.join(result_dir, "test_predictions.npz"))
    with open(os.path.join(result_dir, "val_selected_strategy.json"), "r", encoding="utf-8") as f:
        strategy = json.load(f)

    default_pids, default_y, default_probs = aggregate_patient(
        test_labels, test_probs, test_pids, strategy="mean"
    )
    strat_pids, strat_y, strat_probs = aggregate_patient(
        test_labels,
        test_probs,
        test_pids,
        strategy=strategy["raw_strategy"],
        class_bias=strategy["bias"],
        top_k_ratio=strategy.get("top_k_ratio", 0.33),
    )

    default_metrics = compute_metrics(default_y, default_probs)
    strat_metrics = compute_metrics(strat_y, strat_probs)

    summary = {
        "result_dir": result_dir,
        "n_patients": int(len(default_y)),
        "validation_selected_strategy": strategy,
        "default_patient_mean": default_metrics,
        "validation_selected_strategy_test": strat_metrics,
    }
    with open(os.path.join(out_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    metric_rows = []
    metric_rows.extend(metrics_to_rows("default_patient_mean", default_metrics))
    metric_rows.extend(metrics_to_rows("validation_selected_strategy", strat_metrics))
    write_csv(os.path.join(out_dir, "metrics_summary.csv"), metric_rows)

    print("Bootstrapping default patient mean...")
    ci_default = bootstrap_ci(default_y, default_probs, n_boot=args.n_boot, seed=args.seed)
    print("Bootstrapping validation-selected strategy...")
    ci_strategy = bootstrap_ci(strat_y, strat_probs, n_boot=args.n_boot, seed=args.seed + 1)
    ci = {
        "default_patient_mean": ci_default,
        "validation_selected_strategy": ci_strategy,
    }
    with open(os.path.join(out_dir, "bootstrap_ci.json"), "w", encoding="utf-8") as f:
        json.dump(ci, f, ensure_ascii=False, indent=2)

    ci_rows = []
    for setting, d in ci.items():
        for metric, vals in d.items():
            ci_rows.append({
                "setting": setting,
                "metric": metric,
                "mean": vals["mean"],
                "lower_95": vals["lower"],
                "upper_95": vals["upper"],
                "n_boot_valid": vals["n"],
            })
    write_csv(os.path.join(out_dir, "bootstrap_ci.csv"), ci_rows)

    default_rows = patient_rows(default_pids, default_y, default_probs)
    strat_rows = patient_rows(strat_pids, strat_y, strat_probs)
    write_csv(os.path.join(out_dir, "patient_predictions_default.csv"), default_rows)
    write_csv(os.path.join(out_dir, "patient_predictions_val_strategy.csv"), strat_rows)

    hard_rows = [r for r in strat_rows if r["correct"] == 0]
    hard_rows = sorted(hard_rows, key=lambda r: (r["true_class"], -r["confidence"]))
    write_csv(os.path.join(out_dir, "hard_cases_val_strategy.csv"), hard_rows)

    write_confusion_csv(os.path.join(out_dir, "confusion_matrix_default.csv"), default_metrics["confusion_matrix"])
    write_confusion_csv(os.path.join(out_dir, "confusion_matrix_val_strategy.csv"), strat_metrics["confusion_matrix"])

    print("=" * 80)
    print("V13-REPRO-CLEAN Paper Analysis")
    print("=" * 80)
    for name, m in [("Default patient mean", default_metrics), ("Validation-selected strategy", strat_metrics)]:
        print(f"\n{name}")
        print(f"  Acc={m['accuracy']:.4f}, MacroF1={m['macro_f1']:.4f}, MacroAUC={m['macro_auc']:.4f}")
        for c, cls in enumerate(CLASS_NAMES):
            print(
                f"  {cls}: Recall={m['recall'][c]:.4f}, "
                f"Precision={m['precision'][c]:.4f}, F1={m['f1_per_class'][c]:.4f}, "
                f"AUC={m['auc_per_class'][c]:.4f}"
            )
    print(f"\nSaved analysis to: {out_dir}")


if __name__ == "__main__":
    main()
