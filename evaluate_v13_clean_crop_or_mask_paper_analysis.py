#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper analysis for V13 clean crop / mask experiment.

Outputs:
  1. patient-level prediction CSVs for every preprocessing mode
  2. bootstrap 95% CI for metrics and deltas versus the original image
  3. visual contact sheets showing each crop/mask mode
  4. focused error-review CSVs:
     - all errors
     - Complex -> Simple errors
     - Normal cases correct on original images but wrong after cleanup

This script does not train, tune, or search on the test set.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


CLASS_NAMES = ["Normal", "Simple", "Complex"]


def load_base_module(script_path: str):
    spec = importlib.util.spec_from_file_location("clean_crop_mask_base", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import base module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def compute_metrics(y_true, probs):
    probs = normalize_probs(probs)
    pred = np.argmax(probs, axis=1)
    precision, recall, f1_per, support = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2], zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2], average="macro", zero_division=0
    )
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
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(macro_f1),
        "macro_auc": float(auc_macro),
        "precision": precision.astype(float).tolist(),
        "recall": recall.astype(float).tolist(),
        "f1_per_class": f1_per.astype(float).tolist(),
        "auc_per_class": [float(x) for x in auc_per],
        "support": support.astype(int).tolist(),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1, 2]).astype(int).tolist(),
    }


def patient_aggregate_with_meta(labels, probs, patient_ids, frame_paths, strategy="mean",
                                class_bias=None, top_k_ratio=0.33,
                                confidence_power=2.0, softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": [], "paths": []})
    for y, p, pid, path in zip(labels, probs, patient_ids, frame_paths):
        item = patient_data[str(pid)]
        item["labels"].append(int(y))
        item["probs"].append(np.asarray(p, dtype=np.float64))
        item["paths"].append(str(path))

    rows = []
    y_true, p_probs, ids = [], [], []
    for pid in sorted(patient_data.keys()):
        item = patient_data[pid]
        frame_probs = normalize_probs(np.stack(item["probs"], axis=0))
        y = Counter(item["labels"]).most_common(1)[0][0]
        n_frames = len(frame_probs)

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

        pred = int(np.argmax(p))
        sorted_probs = np.sort(p)
        rows.append({
            "patient_id": pid,
            "true_label": y,
            "true_class": CLASS_NAMES[y],
            "pred_label": pred,
            "pred_class": CLASS_NAMES[pred],
            "correct": int(pred == y),
            "prob_normal": float(p[0]),
            "prob_simple": float(p[1]),
            "prob_complex": float(p[2]),
            "confidence": float(sorted_probs[-1]),
            "margin": float(sorted_probs[-1] - sorted_probs[-2]),
            "n_frames": int(n_frames),
            "representative_path": item["paths"][0],
        })
        y_true.append(y)
        p_probs.append(p)
        ids.append(pid)

    return rows, np.asarray(y_true, dtype=np.int64), normalize_probs(np.asarray(p_probs)), ids


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def metric_row(mode, setting, metrics, baseline=None):
    row = {
        "mode": mode,
        "setting": setting,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_auc": metrics["macro_auc"],
        "recall_normal": metrics["recall"][0],
        "recall_simple": metrics["recall"][1],
        "recall_complex": metrics["recall"][2],
        "precision_normal": metrics["precision"][0],
        "precision_simple": metrics["precision"][1],
        "precision_complex": metrics["precision"][2],
    }
    if baseline is not None:
        row.update({
            "delta_accuracy": metrics["accuracy"] - baseline["accuracy"],
            "delta_macro_f1": metrics["macro_f1"] - baseline["macro_f1"],
            "delta_macro_auc": metrics["macro_auc"] - baseline["macro_auc"],
            "delta_recall_normal": metrics["recall"][0] - baseline["recall"][0],
            "delta_recall_simple": metrics["recall"][1] - baseline["recall"][1],
            "delta_recall_complex": metrics["recall"][2] - baseline["recall"][2],
        })
    return row


def bootstrap_ci(y_true, probs, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    n = len(y_true)
    keys = [
        "accuracy", "macro_f1", "macro_auc",
        "recall_normal", "recall_simple", "recall_complex",
        "precision_normal", "precision_simple", "precision_complex",
    ]
    values = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # AUC requires all classes to appear in the bootstrap sample.
        if len(set(y_true[idx].tolist())) < 3:
            continue
        m = compute_metrics(y_true[idx], probs[idx])
        values["accuracy"].append(m["accuracy"])
        values["macro_f1"].append(m["macro_f1"])
        values["macro_auc"].append(m["macro_auc"])
        for i, name in enumerate(CLASS_NAMES):
            lname = name.lower()
            values[f"recall_{lname}"].append(m["recall"][i])
            values[f"precision_{lname}"].append(m["precision"][i])

    rows = []
    for key in keys:
        arr = np.asarray(values[key], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        rows.append({
            "metric": key,
            "mean": float(np.mean(arr)) if len(arr) else float("nan"),
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else float("nan"),
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else float("nan"),
            "n_boot_valid": int(len(arr)),
        })
    return rows


def bootstrap_delta_ci(y_base, p_base, y_mode, p_mode, n_boot=2000, seed=2026):
    if not np.array_equal(y_base, y_mode):
        raise ValueError("Bootstrap delta requires the same patient order across modes")
    rng = np.random.default_rng(seed)
    y = np.asarray(y_base)
    p_base = np.asarray(p_base)
    p_mode = np.asarray(p_mode)
    n = len(y)
    keys = ["accuracy", "macro_f1", "macro_auc", "recall_normal", "recall_simple", "recall_complex"]
    values = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(set(y[idx].tolist())) < 3:
            continue
        mb = compute_metrics(y[idx], p_base[idx])
        mm = compute_metrics(y[idx], p_mode[idx])
        values["accuracy"].append(mm["accuracy"] - mb["accuracy"])
        values["macro_f1"].append(mm["macro_f1"] - mb["macro_f1"])
        values["macro_auc"].append(mm["macro_auc"] - mb["macro_auc"])
        for i, name in enumerate(CLASS_NAMES):
            values[f"recall_{name.lower()}"].append(mm["recall"][i] - mb["recall"][i])

    rows = []
    for key in keys:
        arr = np.asarray(values[key], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        rows.append({
            "delta_metric": key,
            "mean_delta": float(np.mean(arr)) if len(arr) else float("nan"),
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else float("nan"),
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else float("nan"),
            "n_boot_valid": int(len(arr)),
        })
    return rows


def draw_label(draw, xy, text):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3), fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def make_visual_examples(base, samples, modes, out_dir, per_class=2, size=260):
    chosen = []
    seen = {0: set(), 1: set(), 2: set()}
    for path, label, patient_id in samples:
        if len(seen[label]) >= per_class:
            continue
        if patient_id in seen[label]:
            continue
        seen[label].add(patient_id)
        chosen.append((path, label, patient_id))
        if all(len(v) >= per_class for v in seen.values()):
            break

    os.makedirs(out_dir, exist_ok=True)
    modes = list(modes)
    for idx, (path, label, patient_id) in enumerate(chosen, 1):
        panels = []
        for mode in modes:
            image = Image.open(path).convert("RGB")
            image = base.preprocess_image(image, mode)
            image = image.resize((size, size), Image.BILINEAR)
            canvas = Image.new("RGB", (size, size + 32), (255, 255, 255))
            canvas.paste(image, (0, 32))
            draw = ImageDraw.Draw(canvas)
            draw_label(draw, (6, 6), mode)
            panels.append(canvas)

        sheet = Image.new("RGB", (size * len(panels), size + 32), (255, 255, 255))
        for j, panel in enumerate(panels):
            sheet.paste(panel, (j * size, 0))
        safe_pid = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in patient_id)
        out_path = os.path.join(out_dir, f"{idx:02d}_{CLASS_NAMES[label]}_{safe_pid}.jpg")
        sheet.save(out_path, quality=92)

    return chosen


def write_error_reviews(out_dir, rows_by_mode, baseline_mode="none", setting="validation_selected_strategy"):
    base = {r["patient_id"]: r for r in rows_by_mode[baseline_mode][setting]}

    all_errors = []
    complex_to_simple = []
    normal_drop = []
    changed = []

    for mode, settings in rows_by_mode.items():
        rows = settings[setting]
        for r in rows:
            pid = r["patient_id"]
            b = base[pid]
            item = dict(r)
            item["mode"] = mode
            item["baseline_pred_class"] = b["pred_class"]
            item["baseline_correct"] = b["correct"]
            item["baseline_prob_normal"] = b["prob_normal"]
            item["baseline_prob_simple"] = b["prob_simple"]
            item["baseline_prob_complex"] = b["prob_complex"]
            item["delta_prob_normal"] = float(r["prob_normal"]) - float(b["prob_normal"])
            item["delta_prob_simple"] = float(r["prob_simple"]) - float(b["prob_simple"])
            item["delta_prob_complex"] = float(r["prob_complex"]) - float(b["prob_complex"])

            if r["correct"] == 0:
                all_errors.append(item)
            if r["true_class"] == "Complex" and r["pred_class"] == "Simple":
                complex_to_simple.append(item)
            if (
                mode != baseline_mode
                and r["true_class"] == "Normal"
                and int(b["correct"]) == 1
                and int(r["correct"]) == 0
            ):
                normal_drop.append(item)
            if mode != baseline_mode and r["pred_class"] != b["pred_class"]:
                changed.append(item)

    fieldnames = list(all_errors[0].keys()) if all_errors else []
    write_csv(os.path.join(out_dir, "all_errors_by_mode.csv"), all_errors, fieldnames)
    if complex_to_simple:
        write_csv(os.path.join(out_dir, "complex_to_simple_errors.csv"), complex_to_simple, list(complex_to_simple[0].keys()))
    if normal_drop:
        write_csv(os.path.join(out_dir, "normal_correct_on_original_wrong_after_cleanup.csv"), normal_drop, list(normal_drop[0].keys()))
    if changed:
        write_csv(os.path.join(out_dir, "prediction_changes_vs_original.csv"), changed, list(changed[0].keys()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="checkpoints/heart_3class_v13_repro_clean_20260620_230045")
    parser.add_argument("--data_dir", default="datasets/heart_split 2/test")
    parser.add_argument("--base_script", default="evaluate_v13_clean_crop_or_mask.py")
    parser.add_argument("--training_script", default="train_heart_sci_level_v13_repro_clean.py")
    parser.add_argument("--modes", default="none,mask_top_right,mask_ui_edges,crop_left_main_no_right,crop_main_ultrasound,crop_main_ultrasound_no_top,center_anatomy_control")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--max_models", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--example_per_class", type=int, default=2)
    args = parser.parse_args()

    base = load_base_module(args.base_script)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    module = base.load_training_module(args.training_script)

    with open(os.path.join(args.result_dir, "test_results.json"), "r", encoding="utf-8") as f:
        test_results = json.load(f)
    with open(os.path.join(args.result_dir, "val_selected_strategy.json"), "r", encoding="utf-8") as f:
        strategy = json.load(f)

    manifest = test_results["checkpoint_manifest"]
    weights = np.asarray(test_results["model_weights"], dtype=np.float64)
    if args.max_models and args.max_models > 0:
        manifest = manifest[:args.max_models]
        weights = weights[:args.max_models]
    weights = weights / weights.sum()

    out_dir = os.path.join(args.result_dir, "clean_crop_or_mask_paper_analysis")
    pred_dir = os.path.join(out_dir, "patient_predictions")
    example_dir = os.path.join(out_dir, "visual_examples")
    os.makedirs(pred_dir, exist_ok=True)

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    samples = base.collect_samples(args.data_dir)
    frame_paths = [s[0] for s in samples]
    print(f"Device: {device}")
    print(f"Samples: {len(samples)} frames")
    print(f"Modes: {modes}")

    make_visual_examples(base, samples, modes, example_dir, per_class=args.example_per_class)
    print(f"Saved visual examples to: {example_dir}")

    print(f"Loading {len(manifest)} models...")
    models = []
    for i, item in enumerate(manifest, 1):
        model, missing, unexpected = base.load_model(module, item, device)
        models.append(model)
        print(f"  {i}. {item['name']} missing={len(missing)} unexpected={len(unexpected)} weight={weights[i-1]:.4f}")

    rows_by_mode = {}
    probs_by_mode = {}
    metric_rows = []
    ci_rows = []
    delta_ci_rows = []
    baseline_metrics = {}

    for mode in modes:
        if mode not in base.PREPROCESS_MODES:
            raise ValueError(f"Unknown mode: {mode}")
        print("=" * 80)
        print(f"Mode: {mode}")
        dataset = base.CleanCropMaskDataset(samples, img_size=args.img_size, mode=mode, use_tta=not args.no_tta)

        model_probs = []
        ens_labels = ens_pids = None
        for i, model in enumerate(models, 1):
            labels, probs, _, pids = base.evaluate_model(
                model, dataset, device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            model_probs.append(probs)
            if ens_labels is None:
                ens_labels = labels
                ens_pids = pids
            print(f"  model {i}/{len(models)} done")

        ens_probs = base.weighted_average(model_probs, weights)
        rows_default, y_default, p_default, ids_default = patient_aggregate_with_meta(
            ens_labels, ens_probs, ens_pids, frame_paths, strategy="mean"
        )
        rows_strategy, y_strategy, p_strategy, ids_strategy = patient_aggregate_with_meta(
            ens_labels, ens_probs, ens_pids, frame_paths,
            strategy=strategy["raw_strategy"],
            class_bias=strategy["bias"],
            top_k_ratio=strategy.get("top_k_ratio", 0.33),
        )

        rows_by_mode[mode] = {
            "default_patient_mean": rows_default,
            "validation_selected_strategy": rows_strategy,
        }
        probs_by_mode[mode] = {
            "default_patient_mean": (y_default, p_default, ids_default),
            "validation_selected_strategy": (y_strategy, p_strategy, ids_strategy),
        }

        for setting, y, p, rows in [
            ("default_patient_mean", y_default, p_default, rows_default),
            ("validation_selected_strategy", y_strategy, p_strategy, rows_strategy),
        ]:
            metrics = compute_metrics(y, p)
            if mode == "none":
                baseline_metrics[setting] = metrics
            metric_rows.append(metric_row(mode, setting, metrics, baseline_metrics.get(setting)))
            pred_path = os.path.join(pred_dir, f"{mode}__{setting}.csv")
            write_csv(pred_path, rows)

            for ci in bootstrap_ci(y, p, n_boot=args.n_boot, seed=args.seed):
                ci_rows.append({"mode": mode, "setting": setting, **ci})

            if mode != "none":
                yb, pb, idsb = probs_by_mode["none"][setting]
                if idsb != (ids_default if setting == "default_patient_mean" else ids_strategy):
                    raise ValueError("Patient order changed across modes")
                for dci in bootstrap_delta_ci(yb, pb, y, p, n_boot=args.n_boot, seed=args.seed):
                    delta_ci_rows.append({"mode": mode, "setting": setting, **dci})

            print(
                f"  {setting}: Acc={metrics['accuracy']:.4f}, "
                f"F1={metrics['macro_f1']:.4f}, AUC={metrics['macro_auc']:.4f}, "
                f"R={metrics['recall']}"
            )

    write_csv(os.path.join(out_dir, "metrics_summary.csv"), metric_rows)
    write_csv(os.path.join(out_dir, "bootstrap_ci.csv"), ci_rows)
    write_csv(os.path.join(out_dir, "bootstrap_delta_vs_none_ci.csv"), delta_ci_rows)
    write_error_reviews(out_dir, rows_by_mode)

    with open(os.path.join(out_dir, "analysis_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "use_tta": not args.no_tta,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "modes": modes,
            "strategy": strategy,
            "result_dir": args.result_dir,
        }, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"Saved paper analysis to: {out_dir}")


if __name__ == "__main__":
    main()
