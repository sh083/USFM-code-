#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate publication-ready figures for V13-REPRO-CLEAN.

This script uses saved predictions/results only. It does not train or tune.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


CLASS_NAMES = ["Normal", "Simple CHD", "Complex CHD"]
CLASS_SHORT = ["Normal", "Simple", "Complex"]
COLORS = ["#3568A8", "#D08B2E", "#3A8D5D"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def savefig(fig, out_dir, name):
    png = os.path.join(out_dir, f"{name}.png")
    pdf = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def normalize_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def aggregate_patient(labels, probs, patient_ids, strategy="mean", class_bias=None,
                      top_k_ratio=0.33, confidence_power=2.0, softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_data[str(pid)]["labels"].append(int(y))
        patient_data[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    y_true, p_probs, ids = [], [], []
    for pid in sorted(patient_data.keys()):
        item = patient_data[pid]
        frame_probs = normalize_probs(np.stack(item["probs"], axis=0))
        n_frames = len(frame_probs)
        y = Counter(item["labels"]).most_common(1)[0][0]

        if strategy == "mean":
            p = frame_probs.mean(axis=0)
        elif strategy == "confidence_weighted":
            conf = np.max(frame_probs, axis=1)
            w = np.power(conf, confidence_power)
            w = w / max(w.sum(), 1e-12)
            p = np.sum(frame_probs * w[:, None], axis=0)
        elif strategy == "top_k":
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
            raise ValueError(strategy)

        if class_bias is not None:
            p = p * np.asarray(class_bias, dtype=np.float64)
        p = normalize_probs(np.asarray([p]))[0]
        y_true.append(y)
        p_probs.append(p)
        ids.append(pid)
    return np.asarray(y_true), normalize_probs(np.asarray(p_probs)), ids


def compute_metrics(y_true, probs):
    pred = np.argmax(probs, axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2], zero_division=0
    )
    macro_f1 = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2], average="macro", zero_division=0
    )[2]
    auc_per = [roc_auc_score((y_true == i).astype(int), probs[:, i]) for i in range(3)]
    macro_auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    acc = float((pred == y_true).mean())
    return {
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "macro_auc": float(macro_auc),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": np.asarray(auc_per),
        "support": support,
        "pred": pred,
        "cm": confusion_matrix(y_true, pred, labels=[0, 1, 2]),
    }


def read_csv_dicts(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_confusion(y_true, pred, out_dir):
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / np.maximum(row_sum, 1)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASS_SHORT)
    ax.set_yticks(range(3), CLASS_SHORT)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Patient-level confusion matrix")
    for i in range(3):
        for j in range(3):
            txt = f"{cm[i, j]}\n{cm_pct[i, j]*100:.1f}%"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm_pct[i, j] > 0.55 else "#1f2933", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    savefig(fig, out_dir, "fig1_confusion_matrix_patient_level")


def plot_roc_pr(y_true, probs, metrics, out_dir):
    y_bin = label_binarize(y_true, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=2.2, color=COLORS[i],
                label=f"{name} (AUC={metrics['auc'][i]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#8a8f98", lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Patient-level ROC curves (macro AUC={metrics['macro_auc']:.3f})")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    savefig(fig, out_dir, "fig2_patient_level_roc_curves")

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for i, name in enumerate(CLASS_NAMES):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ap = average_precision_score(y_bin[:, i], probs[:, i])
        ax.plot(recall, precision, lw=2.2, color=COLORS[i],
                label=f"{name} (AP={ap:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Patient-level precision-recall curves")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25)
    savefig(fig, out_dir, "figS1_patient_level_pr_curves")


def plot_per_class_metrics(metrics, out_dir):
    x = np.arange(3)
    width = 0.18
    vals = [
        metrics["recall"],
        metrics["precision"],
        metrics["f1"],
        metrics["auc"],
    ]
    names = ["Recall", "Precision", "F1-score", "AUC"]
    colors = ["#4D79A8", "#E0953B", "#5A9E6F", "#8E6BBE"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for k, v in enumerate(vals):
        ax.bar(x + (k - 1.5) * width, v, width=width, label=names[k], color=colors[k])
    ax.set_xticks(x, CLASS_SHORT)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score")
    ax.set_title("Per-class patient-level performance")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    savefig(fig, out_dir, "fig3_per_class_metrics")


def plot_bootstrap_ci(base_dir, out_dir):
    rows = read_csv_dicts(os.path.join(base_dir, "paper_analysis", "bootstrap_ci.csv"))
    rows = [r for r in rows if r["setting"] == "validation_selected_strategy"]
    wanted = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("macro_auc", "Macro AUC"),
        ("recall_Normal", "Recall Normal"),
        ("recall_Simple", "Recall Simple"),
        ("recall_Complex", "Recall Complex"),
    ]
    data = []
    for key, label in wanted:
        r = next((x for x in rows if x["metric"] == key), None)
        if r:
            data.append((label, float(r["mean"]), float(r["lower_95"]), float(r["upper_95"])))
    if not data:
        return
    labels, mean, low, high = zip(*data)
    y = np.arange(len(labels))
    err = np.vstack([np.asarray(mean) - np.asarray(low), np.asarray(high) - np.asarray(mean)])

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.errorbar(mean, y, xerr=err, fmt="o", color="#284B63", ecolor="#7895A8",
                elinewidth=2.0, capsize=4)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.70, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Score with bootstrap 95% CI")
    ax.set_title("Uncertainty of patient-level performance")
    ax.grid(axis="x", alpha=0.25)
    savefig(fig, out_dir, "fig4_bootstrap_confidence_intervals")


def plot_model_comparison(result_json, out_dir):
    singles = result_json.get("single_models", [])
    labels, f1s, simple_r, complex_r = [], [], [], []
    for i, item in enumerate(singles, 1):
        labels.append(f"M{i}")
        f1s.append(float(item["f1"]))
        r = item.get("per_class_recall", [np.nan, np.nan, np.nan])
        simple_r.append(float(r[1]))
        complex_r.append(float(r[2]))
    labels += ["Ens", "Ens+VS"]
    f1s += [float(result_json["ensemble_patient_default_f1"]), float(result_json["ensemble_patient_best_f1"])]
    simple_r += [np.nan, np.nan]
    complex_r += [np.nan, np.nan]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bars = ax.bar(x, f1s, color=["#7BA6C9"] * len(singles) + ["#4D79A8", "#D08B2E"])
    ax.set_ylim(0.72, 0.92)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Patient-level macro F1")
    ax.set_title("Single models versus ensemble strategies")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2, rotation=90)
    savefig(fig, out_dir, "figS2_model_and_ensemble_comparison")


def plot_strategy_comparison(base_dir, out_dir):
    rows = read_csv_dicts(os.path.join(base_dir, "paper_analysis", "metrics_summary.csv"))
    macro = [r for r in rows if r["class"] == "macro"]
    if len(macro) < 2:
        return
    labels = ["Mean ensemble", "Validation-selected"]
    metrics = ["accuracy", "macro_f1", "macro_auc"]
    display = ["Accuracy", "Macro F1", "Macro AUC"]
    x = np.arange(len(metrics))
    width = 0.34
    vals0 = [float(macro[0][m]) for m in metrics]
    vals1 = [float(macro[1][m]) for m in metrics]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    b0 = ax.bar(x - width / 2, vals0, width, label=labels[0], color="#7BA6C9")
    b1 = ax.bar(x + width / 2, vals1, width, label=labels[1], color="#D08B2E")
    ax.set_xticks(x, display)
    ax.set_ylim(0.84, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score")
    ax.set_title("Patient-level aggregation strategy comparison")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(b0, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    savefig(fig, out_dir, "figS3_aggregation_strategy_comparison")


def plot_clean_crop_sensitivity(base_dir, out_dir):
    path = os.path.join(base_dir, "clean_crop_or_mask", "clean_crop_or_mask_metrics.csv")
    rows = [r for r in read_csv_dicts(path) if r["setting"] == "validation_selected_strategy"]
    if not rows:
        return
    label_map = {
        "none": "Original",
        "mask_top_right": "Mask top/right",
        "mask_ui_edges": "Mask UI edges",
        "crop_left_main_no_right": "Crop no right",
        "crop_main_ultrasound": "Crop main US",
        "crop_main_ultrasound_no_top": "Crop no top",
        "center_anatomy_control": "Mask anatomy",
    }
    labels = [label_map.get(r["mode"], r["mode"]) for r in rows]
    f1 = [float(r["macro_f1"]) for r in rows]
    aucs = [float(r["macro_auc"]) for r in rows]
    colors = ["#4D79A8" if r["mode"] == "none" else "#D08B2E" if "anatomy" in r["mode"] else "#7BA6C9" for r in rows]

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    y = np.arange(len(labels))
    ax.barh(y, f1, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.60, 0.92)
    ax.set_xlabel("Macro F1")
    ax.set_title("Clean crop / mask sensitivity analysis")
    ax.grid(axis="x", alpha=0.25)
    for i, r in enumerate(rows):
        delta = float(r.get("delta_macro_f1", 0) or 0)
        ax.text(f1[i] + 0.004, i, f"{f1[i]:.3f} ({delta:+.3f})", va="center", fontsize=9)
    savefig(fig, out_dir, "fig5_clean_crop_mask_sensitivity_macro_f1")

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    x = np.arange(len(labels))
    ax.plot(x, [float(r["recall_normal"]) for r in rows], marker="o", lw=2, color=COLORS[0], label="Normal")
    ax.plot(x, [float(r["recall_simple"]) for r in rows], marker="o", lw=2, color=COLORS[1], label="Simple")
    ax.plot(x, [float(r["recall_complex"]) for r in rows], marker="o", lw=2, color=COLORS[2], label="Complex")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0.40, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Recall")
    ax.set_title("Class-wise recall under crop/mask perturbations")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    savefig(fig, out_dir, "figS4_clean_crop_mask_class_recall")

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ax.plot(x, aucs, marker="o", lw=2.2, color="#3A8D5D")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0.88, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Macro AUC")
    ax.set_title("AUC stability under crop/mask perturbations")
    ax.grid(axis="y", alpha=0.25)
    for i, val in enumerate(aucs):
        ax.text(i, val + 0.004, f"{val:.3f}", ha="center", fontsize=8)
    savefig(fig, out_dir, "figS5_clean_crop_mask_auc_stability")


def plot_error_summary(base_dir, y_true, pred, probs, out_dir):
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    flows = []
    labels = []
    for i in range(3):
        for j in range(3):
            if i != j and cm[i, j] > 0:
                labels.append(f"{CLASS_SHORT[i]} -> {CLASS_SHORT[j]}")
                flows.append(cm[i, j])
    order = np.argsort(flows)[::-1]
    labels = [labels[i] for i in order]
    flows = [flows[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh(np.arange(len(labels)), flows, color="#C96868")
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of patients")
    ax.set_title("Distribution of patient-level misclassifications")
    ax.grid(axis="x", alpha=0.25)
    for i, v in enumerate(flows):
        ax.text(v + 0.3, i, str(v), va="center")
    savefig(fig, out_dir, "figS6_error_type_distribution")

    correct_prob = probs[np.arange(len(y_true)), y_true]
    pred_conf = probs.max(axis=1)
    correct = pred == y_true
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.hist(pred_conf[correct], bins=np.linspace(0, 1, 21), alpha=0.72, color="#4D79A8", label="Correct")
    ax.hist(pred_conf[~correct], bins=np.linspace(0, 1, 21), alpha=0.72, color="#C96868", label="Incorrect")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Number of patients")
    ax.set_title("Confidence distribution for correct and incorrect predictions")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, out_dir, "figS7_confidence_distribution")

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for i, name in enumerate(CLASS_SHORT):
        ax.hist(correct_prob[y_true == i], bins=np.linspace(0, 1, 21), histtype="step",
                linewidth=2.2, color=COLORS[i], label=name)
    ax.set_xlabel("Probability assigned to the true class")
    ax.set_ylabel("Number of patients")
    ax.set_title("True-class probability distribution")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    savefig(fig, out_dir, "figS8_true_class_probability_distribution")


def parse_training_curves(log_path, out_dir):
    if not log_path or not os.path.exists(log_path):
        return False
    epoch_re = re.compile(r"Epoch\s+(\d+)/(\d+)")
    loss_re = re.compile(r"Loss=([0-9.]+)")
    val_re = re.compile(r"(?:验证|Val).*?F1=([0-9.]+).*?AUC=([0-9.]+)")
    rows = []
    current = None
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = epoch_re.search(line)
            if m:
                current = {"epoch": int(m.group(1)), "loss": np.nan, "val_f1": np.nan, "val_auc": np.nan}
                rows.append(current)
            if current is not None:
                m = loss_re.search(line)
                if m and "训练" in line:
                    current["loss"] = float(m.group(1))
                m = val_re.search(line)
                if m:
                    current["val_f1"] = float(m.group(1))
                    current["val_auc"] = float(m.group(2))
    if not rows:
        return False
    epochs = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    if np.isfinite([r["loss"] for r in rows]).any():
        ax.plot(epochs, [r["loss"] for r in rows], color="#4D79A8", lw=2, label="Training loss")
    if np.isfinite([r["val_f1"] for r in rows]).any():
        ax.plot(epochs, [r["val_f1"] for r in rows], color="#D08B2E", lw=2, label="Validation F1")
    if np.isfinite([r["val_auc"] for r in rows]).any():
        ax.plot(epochs, [r["val_auc"] for r in rows], color="#3A8D5D", lw=2, label="Validation AUC")
    ax.set_xlabel("Epoch")
    ax.set_title("Training dynamics parsed from log")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    savefig(fig, out_dir, "figS9_training_curves_if_available")
    return True


def write_figure_index(out_dir, generated, has_training_curve):
    rows = [
        ("fig1_confusion_matrix_patient_level", "Main", "Patient-level confusion matrix with counts and row-normalized percentages."),
        ("fig2_patient_level_roc_curves", "Main", "One-vs-rest patient-level ROC curves and per-class AUC."),
        ("fig3_per_class_metrics", "Main", "Per-class recall, precision, F1-score, and AUC."),
        ("fig4_bootstrap_confidence_intervals", "Main/Supplement", "Bootstrap 95% confidence intervals for key patient-level metrics."),
        ("fig5_clean_crop_mask_sensitivity_macro_f1", "Main/Supplement", "Sensitivity of macro F1 to UI masking and anatomical control masking."),
        ("figS1_patient_level_pr_curves", "Supplement", "One-vs-rest precision-recall curves."),
        ("figS2_model_and_ensemble_comparison", "Supplement", "Single-model versus ensemble macro F1 comparison."),
        ("figS3_aggregation_strategy_comparison", "Supplement", "Mean aggregation versus validation-selected patient-level strategy."),
        ("figS4_clean_crop_mask_class_recall", "Supplement", "Class-wise recall under crop/mask perturbations."),
        ("figS5_clean_crop_mask_auc_stability", "Supplement", "Macro AUC stability under crop/mask perturbations."),
        ("figS6_error_type_distribution", "Supplement", "Distribution of misclassification directions."),
        ("figS7_confidence_distribution", "Supplement", "Predicted confidence distribution for correct and incorrect predictions."),
        ("figS8_true_class_probability_distribution", "Supplement", "Probability assigned to the true class by ground-truth class."),
    ]
    if has_training_curve:
        rows.append(("figS9_training_curves_if_available", "Supplement", "Training curves parsed from the supplied log."))
    with open(os.path.join(out_dir, "figure_index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure_id", "recommended_location", "description"])
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="checkpoints/heart_3class_v13_repro_clean_20260620_230045")
    parser.add_argument("--log", default="train_log_3class_v13_repro_clean_20260620_230045.log")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    base_dir = args.result_dir
    out_dir = args.out_dir or os.path.join(base_dir, "paper_figures")
    ensure_dir(out_dir)

    pred_npz = np.load(os.path.join(base_dir, "test_predictions.npz"), allow_pickle=True)
    labels = pred_npz["true_labels"]
    probs = normalize_probs(pred_npz["ensemble_probs"])
    pids = pred_npz["patient_ids"]

    with open(os.path.join(base_dir, "val_selected_strategy.json"), encoding="utf-8") as f:
        strategy = json.load(f)
    with open(os.path.join(base_dir, "test_results.json"), encoding="utf-8") as f:
        result_json = json.load(f)

    y_mean, p_mean, _ = aggregate_patient(labels, probs, pids, strategy="mean")
    y_strategy, p_strategy, patient_ids = aggregate_patient(
        labels, probs, pids,
        strategy=strategy["raw_strategy"],
        class_bias=strategy["bias"],
        top_k_ratio=strategy.get("top_k_ratio", 0.33),
    )
    metrics = compute_metrics(y_strategy, p_strategy)

    plot_confusion(y_strategy, metrics["pred"], out_dir)
    plot_roc_pr(y_strategy, p_strategy, metrics, out_dir)
    plot_per_class_metrics(metrics, out_dir)
    plot_bootstrap_ci(base_dir, out_dir)
    plot_model_comparison(result_json, out_dir)
    plot_strategy_comparison(base_dir, out_dir)
    plot_clean_crop_sensitivity(base_dir, out_dir)
    plot_error_summary(base_dir, y_strategy, metrics["pred"], p_strategy, out_dir)
    has_training_curve = parse_training_curves(args.log, out_dir)
    write_figure_index(out_dir, [], has_training_curve)

    summary = {
        "n_patients": int(len(y_strategy)),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_auc": metrics["macro_auc"],
        "recall": metrics["recall"].tolist(),
        "precision": metrics["precision"].tolist(),
        "f1": metrics["f1"].tolist(),
        "auc": metrics["auc"].tolist(),
        "confusion_matrix": metrics["cm"].tolist(),
        "strategy": strategy,
        "has_training_curve_from_log": has_training_curve,
    }
    with open(os.path.join(out_dir, "figure_metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved figures to: {out_dir}")
    print(f"Patients: {len(y_strategy)}")
    print(f"Accuracy={metrics['accuracy']:.4f}, MacroF1={metrics['macro_f1']:.4f}, MacroAUC={metrics['macro_auc']:.4f}")
    print(f"Training curve parsed: {has_training_curve}")


if __name__ == "__main__":
    main()
