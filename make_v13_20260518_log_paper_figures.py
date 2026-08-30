#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate paper-style figures from train_log_3class_v13_20260518_222811.log.

Important limitation:
  This log contains aggregate metrics and confusion matrices, but not per-patient
  probability vectors. Therefore true ROC/PR curves and bootstrap CI cannot be
  reconstructed from this log alone. Those should use the V13-repro-clean saved
  prediction files.
"""

from __future__ import annotations

import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


CLASS_NAMES = ["Normal", "Simple CHD", "Complex CHD"]
CLASS_SHORT = ["Normal", "Simple", "Complex"]
COLORS = ["#3568A8", "#D08B2E", "#3A8D5D"]


FINAL_VAL = {
    "name": "Validation-selected",
    "accuracy": 0.8902,
    "macro_f1": 0.8908,
    "macro_auc": 0.9752,
    "recall": [0.9306, 0.8958, 0.8429],
    "precision": [0.9437, 0.8113, 0.9291],
    "auc": [0.9928, 0.9597, 0.9732],
    "cm": np.array([[134, 9, 1], [7, 129, 8], [1, 21, 118]], dtype=int),
}

WEIGHTED_MEAN = {
    "name": "Weighted mean",
    "accuracy": 0.8855,
    "macro_f1": 0.8850,
    "macro_auc": 0.9682,
    "recall": [0.9375, 0.8125, 0.9071],
    "precision": [0.9310, 0.8667, 0.8581],
    "auc": [0.9897, 0.9509, 0.9642],
    "cm": np.array([[135, 7, 2], [8, 117, 19], [2, 11, 127]], dtype=int),
}

EQUAL_MEAN = {
    "name": "Equal-weight mean",
    "accuracy": 0.8832,
    "macro_f1": 0.8826,
    "macro_auc": 0.9670,
    "recall": [0.9375, 0.8056, 0.9071],
    "precision": [0.9310, 0.8657, 0.8523],
    "auc": [0.9893, 0.9491, 0.9626],
    "cm": np.array([[135, 7, 2], [8, 116, 20], [2, 11, 127]], dtype=int),
}

ORACLE = {
    "name": "Test-set oracle",
    "accuracy": 0.8995,
    "macro_f1": 0.8999,
    "recall": [0.9375, 0.8819, 0.8786],
}

FRAME_RESULTS = [
    ("Equal-weight frame", 0.8090, 0.8128, 0.9347),
    ("Weighted frame", 0.8123, 0.8160, 0.9362),
]

PATIENT_RESULTS = [
    ("Equal-weight patient", 0.8832, 0.8826, 0.9670),
    ("Weighted patient", 0.8855, 0.8850, 0.9682),
    ("Validation-selected", 0.8902, 0.8908, 0.9752),
]

HISTORICAL_AND_MODELS = [
    ("V8 baseline", 0.719),
    ("V11 top-k+bias", 0.739),
    ("V12 ensemble", 0.759),
    ("M1 ResNet50", 0.8600),
    ("M2 ResNet50", 0.8624),
    ("M3 ConvNeXt-B", 0.8548),
    ("M4 ConvNeXt-B", 0.8878),
    ("M5 ConvNeXt-B", 0.8186),
    ("M6 ResNet50-V8", 0.8252),
    ("M7 EffNetV2-S", 0.7816),
    ("M8 EffNetV2-S", 0.7609),
    ("Weighted ensemble", 0.8850),
    ("Val-selected ensemble", 0.8908),
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def savefig(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_top_configs(text, header_marker):
    idx = text.find(header_marker)
    if idx < 0:
        return []
    sub = text[idx:idx + 3500]
    rows = []
    # Examples:
    # top_k(r=0.25)                [0.95, 1.25, 0.9]            0.8958 0.8949 0.9091 0.8889 0.8865
    pat = re.compile(
        r"^\s*(top_k\(r=[^)]+\)|softmax_weighted\(t=[^)]+\)|confidence_weighted\(p=[^)]+\)|mean)"
        r"\s+(None|\[[^\]]+\])\s+"
        r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)",
        re.MULTILINE,
    )
    for m in pat.finditer(sub):
        rows.append({
            "strategy": m.group(1),
            "bias": m.group(2),
            "f1": float(m.group(3)),
            "acc": float(m.group(4)),
            "normal_recall": float(m.group(5)),
            "simple_recall": float(m.group(6)),
            "complex_recall": float(m.group(7)),
        })
    return rows[:20]


def plot_confusion(out_dir):
    cm = FINAL_VAL["cm"]
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASS_SHORT)
    ax.set_yticks(range(3), CLASS_SHORT)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("V13 5.18 patient-level confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{cm[i, j]}\n{pct[i, j] * 100:.1f}%",
                ha="center", va="center",
                color="white" if pct[i, j] > 0.55 else "#1f2933",
                fontsize=10,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    savefig(fig, out_dir, "fig1_v13_20260518_confusion_matrix")


def plot_per_class(out_dir):
    x = np.arange(3)
    width = 0.22
    series = [
        ("Recall", FINAL_VAL["recall"], "#4D79A8"),
        ("Precision", FINAL_VAL["precision"], "#D08B2E"),
        ("AUC", FINAL_VAL["auc"], "#3A8D5D"),
    ]
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    for i, (name, vals, color) in enumerate(series):
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, CLASS_SHORT)
    ax.set_ylim(0.75, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score")
    ax.set_title("V13 5.18 per-class patient-level performance")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, out_dir, "fig2_v13_20260518_per_class_metrics")


def plot_strategy_comparison(out_dir):
    rows = [EQUAL_MEAN, WEIGHTED_MEAN, FINAL_VAL]
    labels = [r["name"] for r in rows]
    metrics = ["accuracy", "macro_f1", "macro_auc"]
    metric_labels = ["Accuracy", "Macro F1", "Macro AUC"]
    x = np.arange(len(metrics))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    colors = ["#9DBAD3", "#4D79A8", "#D08B2E"]
    for i, r in enumerate(rows):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=labels[i], color=colors[i])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    ax.set_xticks(x, metric_labels)
    ax.set_ylim(0.84, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score")
    ax.set_title("Patient-level aggregation strategy comparison")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, out_dir, "fig3_v13_20260518_strategy_comparison")


def plot_model_comparison(out_dir):
    labels = [x[0] for x in HISTORICAL_AND_MODELS]
    vals = [x[1] for x in HISTORICAL_AND_MODELS]
    colors = []
    for label in labels:
        if label.startswith("V") and "M" not in label:
            colors.append("#B8BFC7")
        elif "ensemble" in label.lower():
            colors.append("#D08B2E")
        else:
            colors.append("#7BA6C9")
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylim(0.68, 0.92)
    ax.set_ylabel("Patient-level macro F1")
    ax.set_title("Historical baselines, single models, and V13 ensemble")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    savefig(fig, out_dir, "fig4_v13_20260518_model_comparison")


def plot_top_configs(rows, out_dir, name, title):
    if not rows:
        return
    rows = rows[:10]
    labels = [f"{r['strategy']}\n{r['bias']}" for r in rows]
    vals = [r["f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    x = np.arange(len(rows))
    bars = ax.bar(x, vals, color="#7BA6C9")
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(max(0.86, min(vals) - 0.005), max(vals) + 0.006)
    ax.set_ylabel("Macro F1")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=2, rotation=90)
    savefig(fig, out_dir, name)


def plot_frame_patient(out_dir):
    labels = [x[0] for x in FRAME_RESULTS + PATIENT_RESULTS]
    f1 = [x[2] for x in FRAME_RESULTS + PATIENT_RESULTS]
    aucs = [x[3] for x in FRAME_RESULTS + PATIENT_RESULTS]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    b1 = ax.bar(x - width/2, f1, width, label="Macro F1", color="#4D79A8")
    b2 = ax.bar(x + width/2, aucs, width, label="Macro AUC", color="#3A8D5D")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylim(0.78, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score")
    ax.set_title("Frame-level versus patient-level performance")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    savefig(fig, out_dir, "figS1_v13_20260518_frame_vs_patient")


def plot_error_flow(out_dir):
    cm = FINAL_VAL["cm"]
    labels, vals = [], []
    for i in range(3):
        for j in range(3):
            if i != j and cm[i, j] > 0:
                labels.append(f"{CLASS_SHORT[i]} -> {CLASS_SHORT[j]}")
                vals.append(int(cm[i, j]))
    order = np.argsort(vals)[::-1]
    labels = [labels[i] for i in order]
    vals = [vals[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.barh(np.arange(len(vals)), vals, color="#C96868")
    ax.set_yticks(np.arange(len(vals)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of patients")
    ax.set_title("V13 5.18 patient-level error directions")
    ax.grid(axis="x", alpha=0.25)
    ax.bar_label(bars, fontsize=9, padding=3)
    savefig(fig, out_dir, "figS2_v13_20260518_error_directions")


def plot_oracle_caveat(out_dir):
    labels = ["Validation-selected\n(reportable)", "Test-set oracle\n(not reportable)"]
    f1 = [FINAL_VAL["macro_f1"], ORACLE["macro_f1"]]
    acc = [FINAL_VAL["accuracy"], ORACLE["accuracy"]]
    x = np.arange(2)
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    b1 = ax.bar(x - width/2, f1, width, label="Macro F1", color=["#D08B2E", "#B8BFC7"])
    b2 = ax.bar(x + width/2, acc, width, label="Accuracy", color=["#4D79A8", "#D5D8DC"])
    ax.set_xticks(x, labels)
    ax.set_ylim(0.86, 0.915)
    ax.set_ylabel("Score")
    ax.set_title("Validation-selected result versus test-set oracle")
    ax.text(1, 0.862, "Oracle uses test labels for strategy selection;\nshow only as sensitivity analysis.", ha="center", va="bottom", fontsize=9)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(b1, fmt="%.4f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.4f", fontsize=8, padding=2)
    savefig(fig, out_dir, "figS3_v13_20260518_oracle_caveat")


def write_index(out_dir, val_rows, oracle_rows):
    rows = [
        ("fig1_v13_20260518_confusion_matrix", "Main", "Patient-level confusion matrix for the validation-selected V13 strategy."),
        ("fig2_v13_20260518_per_class_metrics", "Main", "Per-class recall, precision, and AUC from the V13 5.18 log."),
        ("fig3_v13_20260518_strategy_comparison", "Main/Supplement", "Equal mean, weighted mean, and validation-selected patient-level strategy comparison."),
        ("fig4_v13_20260518_model_comparison", "Supplement", "Historical baselines, single V13 models, weighted ensemble, and validation-selected ensemble."),
        ("fig5_v13_20260518_validation_top10_strategy_search", "Supplement", "Top validation-selected strategy configurations from the log."),
        ("figS1_v13_20260518_frame_vs_patient", "Supplement", "Frame-level versus patient-level F1/AUC."),
        ("figS2_v13_20260518_error_directions", "Supplement", "Patient-level misclassification directions."),
        ("figS3_v13_20260518_oracle_caveat", "Supplement only", "Comparison with test-set oracle; not appropriate as the main reportable result."),
    ]
    with open(os.path.join(out_dir, "figure_index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure_id", "recommended_location", "description"])
        w.writerows(rows)

    with open(os.path.join(out_dir, "parsed_strategy_top20_validation.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = ["strategy", "bias", "f1", "acc", "normal_recall", "simple_recall", "complex_recall"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(val_rows)
    with open(os.path.join(out_dir, "parsed_strategy_top20_oracle.csv"), "w", newline="", encoding="utf-8") as f:
        fieldnames = ["strategy", "bias", "f1", "acc", "normal_recall", "simple_recall", "complex_recall"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(oracle_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="train_log_3class_v13_20260518_222811.log")
    parser.add_argument("--out_dir", default="checkpoints/v13_20260518_log_paper_figures")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    with open(args.log, encoding="utf-8", errors="ignore") as f:
        text = f.read()

    val_rows = parse_top_configs(text, "在验证集(集成)上搜索最佳病人级决策策略")
    oracle_rows = parse_top_configs(text, "在测试集(Oracle)上搜索最佳病人级决策策略")

    plot_confusion(args.out_dir)
    plot_per_class(args.out_dir)
    plot_strategy_comparison(args.out_dir)
    plot_model_comparison(args.out_dir)
    plot_top_configs(
        val_rows,
        args.out_dir,
        "fig5_v13_20260518_validation_top10_strategy_search",
        "Top validation-selected strategy configurations",
    )
    plot_frame_patient(args.out_dir)
    plot_error_flow(args.out_dir)
    plot_oracle_caveat(args.out_dir)
    write_index(args.out_dir, val_rows, oracle_rows)

    print(f"Saved V13 20260518 log-derived paper figures to: {args.out_dir}")
    print("Main reportable result: validation-selected strategy")
    print(f"Accuracy={FINAL_VAL['accuracy']:.4f}, MacroF1={FINAL_VAL['macro_f1']:.4f}, MacroAUC={FINAL_VAL['macro_auc']:.4f}")
    print("ROC/PR curves and bootstrap CI cannot be reconstructed from this log alone.")


if __name__ == "__main__":
    main()
