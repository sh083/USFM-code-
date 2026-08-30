#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a paper-ready package for the strongest traceable 700-stage ConvNeXt-B
single model.

This script does not train and does not load any ensemble checkpoints. It:
  1. Loads one ConvNeXt-B checkpoint.
  2. Runs TTA inference on validation and test sets.
  3. Selects the patient-level aggregation strategy on validation only.
  4. Applies the selected strategy once to test.
  5. Saves predictions, metrics, bootstrap CIs, ROC/PR/confusion figures.
  6. Generates Grad-CAM examples for correct and error cases.
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLASS_NAMES = ["Normal", "Simple", "Complex"]
CLASS_DIRS = ["normal717", "simple718", "complex702"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def configure_matplotlib():
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })


def save_figure(fig, out_base: Path, dpi: int = 600):
    fig.savefig(str(out_base) + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(str(out_base) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out_base) + ".svg", bbox_inches="tight")
    plt.close(fig)


def load_training_module(script_path: str):
    spec = importlib.util.spec_from_file_location("v13_repro_clean", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def load_convnext_model(module, checkpoint_path: str, device: torch.device):
    model = module.ConvNeXtModel(num_classes=3).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    return model, missing, unexpected


class TTADatasetWithPaths(Dataset):
    def __init__(self, base_dataset, tta_transforms):
        self.base_dataset = base_dataset
        self.tta_transforms = tta_transforms

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img_path, label, patient_id = self.base_dataset.samples[idx]
        image = Image.open(img_path).convert("RGB")
        augmented = [t(image) for t in self.tta_transforms]
        return torch.stack(augmented), label, patient_id, img_path


@torch.no_grad()
def predict_tta(model, dataset, device, tta_transforms, batch_size=6, num_workers=4,
                log_fn=None, name="dataset", progress_every=100, use_amp=True):
    loader = DataLoader(
        TTADatasetWithPaths(dataset, tta_transforms),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    labels, probs, pids, paths = [], [], [], []
    model.eval()
    total_batches = len(loader)
    for batch_idx, (images_stack, y, patient_id, img_path) in enumerate(loader, 1):
        b, n, c, h, w = images_stack.shape
        images_flat = images_stack.view(b * n, c, h, w).to(device)
        with torch.cuda.amp.autocast(enabled=bool(use_amp and device.type == "cuda")):
            logits = model(images_flat)
        p = F.softmax(logits, dim=1).view(b, n, -1).mean(dim=1)
        labels.extend(y.numpy().astype(int).tolist())
        probs.extend(p.cpu().numpy().tolist())
        pids.extend([str(x) for x in patient_id])
        paths.extend([str(x) for x in img_path])
        if log_fn is not None and (batch_idx == 1 or batch_idx % progress_every == 0 or batch_idx == total_batches):
            log_fn(f"  {name} TTA batch {batch_idx}/{total_batches}")
    probs = normalize_probs(np.asarray(probs, dtype=np.float64))
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(probs, axis=1)
    return {
        "labels": labels,
        "probs": probs,
        "preds": preds,
        "patient_ids": np.asarray(pids, dtype=object),
        "image_paths": np.asarray(paths, dtype=object),
    }


def save_frame_predictions(path: Path, pred: dict):
    np.savez(
        path,
        labels=pred["labels"],
        probs=pred["probs"],
        preds=pred["preds"],
        patient_ids=pred["patient_ids"],
        image_paths=pred["image_paths"],
    )


def load_frame_predictions(path: Path):
    data = np.load(path, allow_pickle=True)
    return {
        "labels": np.asarray(data["labels"], dtype=np.int64),
        "probs": normalize_probs(np.asarray(data["probs"], dtype=np.float64)),
        "preds": np.asarray(data["preds"], dtype=np.int64),
        "patient_ids": np.asarray(data["patient_ids"], dtype=object),
        "image_paths": np.asarray(data["image_paths"], dtype=object),
    }


def aggregate_patient(labels, probs, patient_ids, strategy="mean", class_bias=None,
                      top_k_ratio=0.33, confidence_power=2.0,
                      softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_data[str(pid)]["labels"].append(int(y))
        patient_data[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    out_pids, y_true, agg_probs, n_frames = [], [], [], []
    for pid in sorted(patient_data.keys()):
        item = patient_data[pid]
        frame_probs = normalize_probs(np.stack(item["probs"], axis=0))
        true_label = Counter(item["labels"]).most_common(1)[0][0]
        n = len(frame_probs)

        if strategy == "mean":
            p = frame_probs.mean(axis=0)
        elif strategy == "confidence_weighted":
            conf = np.max(frame_probs, axis=1)
            w = np.power(conf, confidence_power)
            w = w / max(w.sum(), 1e-12)
            p = np.sum(frame_probs * w[:, None], axis=0)
        elif strategy == "top_k":
            k = max(3, int(n * float(top_k_ratio)))
            conf = np.max(frame_probs, axis=1)
            idx = np.argsort(conf)[-k:]
            p = frame_probs[idx].mean(axis=0)
        elif strategy == "top_k_per_class":
            k = max(3, int(n * float(top_k_ratio)))
            p = np.zeros(3, dtype=np.float64)
            for c in range(3):
                idx = np.argsort(frame_probs[:, c])[-k:]
                p[c] = frame_probs[idx, c].mean()
        elif strategy == "softmax_weighted":
            conf = np.max(frame_probs, axis=1)
            temp = max(float(softmax_temperature), 1e-8)
            w = np.exp((conf - conf.max()) / temp)
            w = w / max(w.sum(), 1e-12)
            p = np.sum(frame_probs * w[:, None], axis=0)
        elif strategy == "median":
            p = np.median(frame_probs, axis=0)
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        if class_bias is not None:
            p = p * np.asarray(class_bias, dtype=np.float64)
        p = normalize_probs(np.asarray([p]))[0]
        out_pids.append(pid)
        y_true.append(true_label)
        agg_probs.append(p)
        n_frames.append(n)

    return (
        np.asarray(out_pids, dtype=object),
        np.asarray(y_true, dtype=np.int64),
        normalize_probs(np.asarray(agg_probs)),
        np.asarray(n_frames, dtype=np.int64),
    )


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
        auc_per = [roc_auc_score((y_true == c).astype(int), probs[:, c]) for c in range(3)]
    except Exception:
        auc_macro = float("nan")
        auc_per = [float("nan")] * 3
    try:
        ap_macro = average_precision_score(
            np.eye(3, dtype=int)[y_true], probs, average="macro"
        )
        ap_per = [
            average_precision_score((y_true == c).astype(int), probs[:, c])
            for c in range(3)
        ]
    except Exception:
        ap_macro = float("nan")
        ap_per = [float("nan")] * 3
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auc": float(auc_macro),
        "macro_ap": float(ap_macro),
        "precision": precision.astype(float).tolist(),
        "recall": recall.astype(float).tolist(),
        "f1_per_class": f1_per.astype(float).tolist(),
        "auc_per_class": [float(x) for x in auc_per],
        "ap_per_class": [float(x) for x in ap_per],
        "support": support.astype(int).tolist(),
        "confusion_matrix": cm.astype(int).tolist(),
    }


def search_strategy(labels, probs, patient_ids):
    strategies = ["mean", "confidence_weighted", "top_k", "top_k_per_class", "softmax_weighted", "median"]
    biases = [
        None,
        [1.0, 1.05, 1.0], [1.0, 1.1, 1.0], [1.0, 1.2, 1.0],
        [1.0, 1.1, 0.95], [1.0, 1.2, 0.95], [1.0, 1.3, 0.9],
        [0.95, 1.1, 1.0], [0.95, 1.2, 1.0], [0.95, 1.25, 0.9],
        [0.9, 1.1, 1.05], [0.9, 1.2, 1.1], [0.85, 1.2, 1.1],
        [0.8, 1.5, 1.0],
    ]
    rows = []
    for strategy in strategies:
        for bias in biases:
            if strategy in {"top_k", "top_k_per_class"}:
                for ratio in [0.2, 0.25, 0.33, 0.4, 0.5]:
                    pids, y, p, _ = aggregate_patient(
                        labels, probs, patient_ids, strategy=strategy,
                        class_bias=bias, top_k_ratio=ratio)
                    m = compute_metrics(y, p)
                    rows.append({
                        "strategy": f"{strategy}(r={ratio})",
                        "raw_strategy": strategy,
                        "top_k_ratio": ratio,
                        "bias": bias,
                        "macro_f1": m["macro_f1"],
                        "accuracy": m["accuracy"],
                        "macro_auc": m["macro_auc"],
                        "min_recall": min(m["recall"]),
                        "recall": m["recall"],
                    })
            elif strategy == "softmax_weighted":
                for temp in [0.1, 0.15, 0.2, 0.3, 0.5]:
                    pids, y, p, _ = aggregate_patient(
                        labels, probs, patient_ids, strategy=strategy,
                        class_bias=bias, softmax_temperature=temp)
                    m = compute_metrics(y, p)
                    rows.append({
                        "strategy": f"{strategy}(t={temp})",
                        "raw_strategy": strategy,
                        "top_k_ratio": 0.33,
                        "bias": bias,
                        "macro_f1": m["macro_f1"],
                        "accuracy": m["accuracy"],
                        "macro_auc": m["macro_auc"],
                        "min_recall": min(m["recall"]),
                        "recall": m["recall"],
                    })
            else:
                pids, y, p, _ = aggregate_patient(
                    labels, probs, patient_ids, strategy=strategy, class_bias=bias)
                m = compute_metrics(y, p)
                rows.append({
                    "strategy": strategy,
                    "raw_strategy": strategy,
                    "top_k_ratio": 0.33,
                    "bias": bias,
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "macro_auc": m["macro_auc"],
                    "min_recall": min(m["recall"]),
                    "recall": m["recall"],
                })
    for r in rows:
        r["composite"] = 0.6 * r["macro_f1"] + 0.4 * r["min_recall"]
    rows.sort(key=lambda x: x["composite"], reverse=True)
    return rows[0], rows


def bootstrap_ci(y_true, probs, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = normalize_probs(probs)
    n = len(y_true)
    rows = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 3:
            continue
        m = compute_metrics(y_true[idx], probs[idx])
        row = {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_auc": m["macro_auc"],
            "macro_ap": m["macro_ap"],
        }
        for c, name in enumerate(CLASS_NAMES):
            row[f"recall_{name}"] = m["recall"][c]
            row[f"precision_{name}"] = m["precision"][c]
            row[f"f1_{name}"] = m["f1_per_class"][c]
            row[f"auc_{name}"] = m["auc_per_class"][c]
            row[f"ap_{name}"] = m["ap_per_class"][c]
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def patient_rows(pids, y_true, probs, n_frames):
    preds = np.argmax(probs, axis=1)
    rows = []
    for i, pid in enumerate(pids):
        rows.append({
            "patient_id": str(pid),
            "true_label": int(y_true[i]),
            "true_class": CLASS_NAMES[int(y_true[i])],
            "pred_label": int(preds[i]),
            "pred_class": CLASS_NAMES[int(preds[i])],
            "correct": int(preds[i] == y_true[i]),
            "prob_Normal": float(probs[i, 0]),
            "prob_Simple": float(probs[i, 1]),
            "prob_Complex": float(probs[i, 2]),
            "confidence": float(np.max(probs[i])),
            "n_frames": int(n_frames[i]),
        })
    return rows


def metrics_rows(setting, metrics):
    rows = [{
        "setting": setting,
        "class": "macro",
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_auc": metrics["macro_auc"],
        "macro_ap": metrics["macro_ap"],
        "recall": "",
        "precision": "",
        "f1": "",
        "auc": "",
        "ap": "",
        "support": sum(metrics["support"]),
    }]
    for c, cls in enumerate(CLASS_NAMES):
        rows.append({
            "setting": setting,
            "class": cls,
            "accuracy": "",
            "macro_f1": "",
            "macro_auc": "",
            "macro_ap": "",
            "recall": metrics["recall"][c],
            "precision": metrics["precision"][c],
            "f1": metrics["f1_per_class"][c],
            "auc": metrics["auc_per_class"][c],
            "ap": metrics["ap_per_class"][c],
            "support": metrics["support"][c],
        })
    return rows


def plot_confusion_matrix(cm, out_base: Path):
    cm = np.asarray(cm, dtype=int)
    row_sum = cm.sum(axis=1, keepdims=True)
    pct = cm / np.maximum(row_sum, 1)
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASS_NAMES, rotation=35, ha="right")
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    for i in range(3):
        for j in range(3):
            color = "white" if pct[i, j] > 0.55 else "#222222"
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]*100:.1f}%", ha="center", va="center",
                    color=color, fontsize=7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized proportion")
    ax.set_title("Patient-level confusion matrix")
    save_figure(fig, out_base)


def plot_roc_pr(y_true, probs, out_dir: Path):
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    for c, name in enumerate(CLASS_NAMES):
        binary = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(binary, probs[:, c])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[c], lw=1.6, label=f"{name} AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Patient-level ROC")
    ax.legend(loc="lower right", fontsize=6)
    ax.grid(alpha=0.2)
    save_figure(fig, out_dir / "fig_roc_patient_level")

    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    for c, name in enumerate(CLASS_NAMES):
        binary = (y_true == c).astype(int)
        precision, recall, _ = precision_recall_curve(binary, probs[:, c])
        ap = average_precision_score(binary, probs[:, c])
        ax.plot(recall, precision, color=colors[c], lw=1.6, label=f"{name} AP={ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Patient-level precision-recall")
    ax.legend(loc="lower left", fontsize=6)
    ax.grid(alpha=0.2)
    save_figure(fig, out_dir / "fig_pr_patient_level")


def plot_bootstrap(ci, out_base: Path):
    keys = ["accuracy", "macro_f1", "macro_auc", "recall_Normal", "recall_Simple", "recall_Complex"]
    labels = ["Accuracy", "Macro F1", "Macro AUC", "Normal recall", "Simple recall", "Complex recall"]
    means = np.asarray([ci[k]["mean"] for k in keys])
    lower = np.asarray([ci[k]["lower"] for k in keys])
    upper = np.asarray([ci[k]["upper"] for k in keys])
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.errorbar(means, y, xerr=[means - lower, upper - means], fmt="o",
                color="#2F6B9A", ecolor="#8AB6D6", elinewidth=1.4, capsize=3)
    ax.set_yticks(y, labels)
    ax.set_xlim(0.55, 1.01)
    ax.set_xlabel("Metric value with 95% bootstrap CI")
    ax.grid(axis="x", alpha=0.2)
    ax.set_title("Patient-level uncertainty")
    save_figure(fig, out_base)


def plot_per_class_metrics(metrics, out_base: Path):
    x = np.arange(3)
    width = 0.25
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(x - width, metrics["recall"], width, label="Recall", color="#4C78A8")
    ax.bar(x, metrics["precision"], width, label="Precision", color="#F58518")
    ax.bar(x + width, metrics["f1_per_class"], width, label="F1", color="#54A24B")
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class patient-level metrics")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6)
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, out_base)


def pil_to_tensor(image: Image.Image, img_size: int):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image.convert("RGB"))


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self):
        for h in self.handles:
            h.remove()

    def __call__(self, image_tensor, target_class: int):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor.unsqueeze(0))
        prob = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        score = logits[0, int(target_class)]
        score.backward()
        acts = self.activations[0]
        grads = self.gradients[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / torch.clamp(cam.max(), min=1e-8)
        return cam.detach().cpu().numpy(), prob


def heatmap_to_rgb(cam):
    cam = np.clip(np.asarray(cam, dtype=np.float32), 0, 1)
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def make_overlay(image, cam, alpha=0.42):
    base = image.convert("RGB")
    heat = Image.fromarray(heatmap_to_rgb(cam)).resize(base.size, Image.BILINEAR)
    return Image.blend(base, heat, alpha=alpha)


def add_caption(image, caption):
    image = image.convert("RGB")
    pad = 34
    out = Image.new("RGB", (image.width, image.height + pad), "white")
    out.paste(image, (0, pad))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw.text((8, 8), caption, fill=(0, 0, 0), font=font)
    return out


def make_triptych(original, cam, caption):
    original = original.convert("RGB")
    heat = Image.fromarray(heatmap_to_rgb(cam)).resize(original.size)
    overlay = make_overlay(original, cam)
    gap = 8
    canvas = Image.new("RGB", (original.width * 3 + gap * 2, original.height), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(heat, (original.width + gap, 0))
    canvas.paste(overlay, ((original.width + gap) * 2, 0))
    return add_caption(canvas, caption)


def patient_id_to_dir(data_dir, patient_id):
    class_dir, patient_folder = str(patient_id).split("_", 1)
    return Path(data_dir) / class_dir / patient_folder


def list_patient_images(data_dir, patient_id):
    pdir = patient_id_to_dir(data_dir, patient_id)
    paths = []
    for name in sorted(os.listdir(pdir)):
        path = pdir / name
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            paths.append(str(path))
    return paths


@torch.no_grad()
def score_images(model, image_paths, img_size, device):
    rows = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        x = pil_to_tensor(image, img_size).to(device)
        logits = model(x.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        rows.append({
            "path": path,
            "probs": probs,
            "pred": int(np.argmax(probs)),
            "confidence": float(np.max(probs)),
        })
    return rows


def select_gradcam_patients(patient_prediction_rows, n_correct_per_class=4, n_errors=12):
    correct_cases = []
    for c, name in enumerate(CLASS_NAMES):
        rows = [r for r in patient_prediction_rows if int(r["true_label"]) == c and int(r["correct"]) == 1]
        rows = sorted(rows, key=lambda r: float(r["confidence"]), reverse=True)
        for r in rows[:n_correct_per_class]:
            correct_cases.append({**r, "group": f"correct_{name}"})

    error_rows = [r for r in patient_prediction_rows if int(r["correct"]) == 0]
    priority = []
    for r in error_rows:
        t = int(r["true_label"])
        p = int(r["pred_label"])
        score = 0
        if t == 2 and p == 1:
            score = 5
        elif t == 1 and p == 2:
            score = 4
        elif t == 1:
            score = 3
        elif t == 2:
            score = 2
        priority.append((score, float(r["confidence"]), r))
    priority.sort(key=lambda x: (x[0], x[1]), reverse=True)
    errors = []
    for _, _, r in priority[:n_errors]:
        errors.append({**r, "group": f"error_{r['true_class']}_to_{r['pred_class']}"})
    return correct_cases + errors


def generate_gradcam_cases(model, data_dir, cases, out_dir, img_size, device):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    gradcam = GradCAM(model, model.cbam4)
    try:
        for i, case in enumerate(cases, 1):
            patient_id = case["patient_id"]
            true_label = int(case["true_label"])
            pred_label = int(case["pred_label"])
            image_paths = list_patient_images(data_dir, patient_id)
            scored = score_images(model, image_paths, img_size, device)
            target_frames = [r for r in scored if r["pred"] == pred_label]
            if not target_frames:
                target_frames = scored
            selected = sorted(target_frames, key=lambda r: r["confidence"], reverse=True)[:2]
            group_dir = out_dir / case["group"]
            group_dir.mkdir(parents=True, exist_ok=True)
            for j, item in enumerate(selected, 1):
                image = Image.open(item["path"]).convert("RGB")
                x = pil_to_tensor(image, img_size).to(device)
                cam, frame_probs = gradcam(x, pred_label)
                cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
                cam = np.asarray(cam_img, dtype=np.float32) / 255.0
                caption = (
                    f"{patient_id} | true={CLASS_NAMES[true_label]} | pred={CLASS_NAMES[pred_label]} | "
                    f"patient_conf={float(case['confidence']):.3f} | frame_conf={item['confidence']:.3f}"
                )
                triptych = make_triptych(image, cam, caption)
                stem = f"{i:03d}_{patient_id}_frame{j}_{Path(item['path']).stem}"
                out_path = group_dir / f"{stem}.jpg"
                triptych.save(out_path, quality=95)
                manifest.append({
                    "patient_id": patient_id,
                    "group": case["group"],
                    "true_class": CLASS_NAMES[true_label],
                    "pred_class": CLASS_NAMES[pred_label],
                    "patient_confidence": float(case["confidence"]),
                    "frame_confidence": item["confidence"],
                    "image_path": item["path"],
                    "gradcam_path": str(out_path),
                    "prob_Normal": float(frame_probs[0]),
                    "prob_Simple": float(frame_probs[1]),
                    "prob_Complex": float(frame_probs[2]),
                })
    finally:
        gradcam.close()
    write_csv(out_dir / "manifest.csv", manifest)
    html_rows = []
    for row in manifest:
        rel = os.path.relpath(row["gradcam_path"], out_dir)
        html_rows.append(
            f"<tr><td>{html.escape(row['group'])}</td><td>{html.escape(row['patient_id'])}</td>"
            f"<td>{html.escape(row['true_class'])}</td><td>{html.escape(row['pred_class'])}</td>"
            f"<td><img src='{html.escape(rel)}' style='max-width:960px'></td></tr>"
        )
    index = "<html><body><h1>ConvNeXt-B single-model Grad-CAM</h1><table>" + "\n".join(html_rows) + "</table></body></html>"
    with open(out_dir / "index.html", "w", encoding="utf-8") as f:
        f.write(index)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training_script", default="train_heart_sci_level_v13_repro_clean.py")
    parser.add_argument("--checkpoint", default="checkpoints/heart_3class_v12_20260425_135106/convnext_base_best.pth")
    parser.add_argument("--data_dir", default="datasets/heart_split 2")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--gradcam_correct_per_class", type=int, default=4)
    parser.add_argument("--gradcam_errors", type=int, default=12)
    args = parser.parse_args()

    configure_matplotlib()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir or f"checkpoints/heart_3class_convnext_b_700_single_paper_{timestamp}")
    fig_dir = out_dir / "paper_figures"
    analysis_dir = out_dir / "paper_analysis"
    gradcam_dir = out_dir / "gradcam_cases"
    fig_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "run.log"
    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    log(f"Checkpoint: {args.checkpoint}")
    log(f"Data dir: {args.data_dir}")
    log(f"Output dir: {out_dir}")

    module = load_training_module(args.training_script)
    model, missing, unexpected = load_convnext_model(module, args.checkpoint, device)
    log(f"Loaded ConvNeXt-B: missing={len(missing)}, unexpected={len(unexpected)}")

    val_transform = module.get_transforms(args.img_size, is_train=False)
    val_dataset = module.HeartUltrasound3ClassDataset(os.path.join(args.data_dir, "val"), transform=val_transform)
    test_dataset = module.HeartUltrasound3ClassDataset(os.path.join(args.data_dir, "test"), transform=val_transform)
    tta_transforms = module.get_tta_transforms(args.img_size)

    val_cache = out_dir / "val_frame_predictions.npz"
    test_cache = out_dir / "test_frame_predictions.npz"
    if val_cache.exists():
        log(f"Loading cached validation predictions: {val_cache}")
        val_pred = load_frame_predictions(val_cache)
    else:
        log("Running validation TTA inference...")
        val_pred = predict_tta(
            model, val_dataset, device, tta_transforms, args.batch_size,
            args.num_workers, log_fn=log, name="validation",
            use_amp=not args.disable_amp)
        save_frame_predictions(val_cache, val_pred)
        log(f"Saved validation predictions: {val_cache}")

    if test_cache.exists():
        log(f"Loading cached test predictions: {test_cache}")
        test_pred = load_frame_predictions(test_cache)
    else:
        log("Running test TTA inference...")
        test_pred = predict_tta(
            model, test_dataset, device, tta_transforms, args.batch_size,
            args.num_workers, log_fn=log, name="test",
            use_amp=not args.disable_amp)
        save_frame_predictions(test_cache, test_pred)
        log(f"Saved test predictions: {test_cache}")

    best_strategy, strategy_rows = search_strategy(
        val_pred["labels"], val_pred["probs"], val_pred["patient_ids"])
    write_csv(analysis_dir / "validation_strategy_search.csv", [
        {
            "rank": i + 1,
            "strategy": r["strategy"],
            "raw_strategy": r["raw_strategy"],
            "top_k_ratio": r["top_k_ratio"],
            "bias": json.dumps(r["bias"]),
            "macro_f1": r["macro_f1"],
            "accuracy": r["accuracy"],
            "macro_auc": r["macro_auc"],
            "min_recall": r["min_recall"],
            "recall_Normal": r["recall"][0],
            "recall_Simple": r["recall"][1],
            "recall_Complex": r["recall"][2],
            "composite": r["composite"],
        }
        for i, r in enumerate(strategy_rows)
    ])
    save_json(out_dir / "val_selected_strategy.json", best_strategy)
    log(f"Validation-selected strategy: {best_strategy}")

    settings = {
        "patient_mean": {"strategy": "mean", "class_bias": None, "top_k_ratio": 0.33},
        "patient_val_selected": {
            "strategy": best_strategy["raw_strategy"],
            "class_bias": best_strategy["bias"],
            "top_k_ratio": best_strategy["top_k_ratio"],
        },
    }

    final = {
        "version": "convnext_b_700_single_paper_package",
        "checkpoint": args.checkpoint,
        "data_dir": args.data_dir,
        "timestamp": timestamp,
        "test_oracle": "disabled",
        "settings": {},
    }
    metric_rows = []
    selected_rows_for_gradcam = None
    selected_y = selected_probs = selected_pids = selected_nframes = None

    for name, cfg in settings.items():
        pids, y_true, probs, n_frames = aggregate_patient(
            test_pred["labels"], test_pred["probs"], test_pred["patient_ids"],
            strategy=cfg["strategy"], class_bias=cfg["class_bias"], top_k_ratio=cfg["top_k_ratio"])
        metrics = compute_metrics(y_true, probs)
        rows = patient_rows(pids, y_true, probs, n_frames)
        write_csv(analysis_dir / f"{name}_patient_predictions.csv", rows)
        write_csv(analysis_dir / f"{name}_confusion_matrix.csv", [
            {"true_class": CLASS_NAMES[i], **{CLASS_NAMES[j]: metrics["confusion_matrix"][i][j] for j in range(3)}}
            for i in range(3)
        ])
        metric_rows.extend(metrics_rows(name, metrics))
        ci = bootstrap_ci(y_true, probs, n_boot=args.n_boot, seed=args.seed)
        save_json(analysis_dir / f"{name}_bootstrap_ci.json", ci)
        write_csv(analysis_dir / f"{name}_bootstrap_ci.csv", [
            {"metric": k, **v} for k, v in ci.items()
        ])
        final["settings"][name] = {"config": cfg, "metrics": metrics, "bootstrap_ci": ci}
        np.savez(out_dir / f"{name}_patient_predictions.npz",
                 patient_ids=pids, true_labels=y_true, patient_probs=probs, n_frames=n_frames)
        log(f"{name}: Acc={metrics['accuracy']:.4f}, F1={metrics['macro_f1']:.4f}, "
            f"AUC={metrics['macro_auc']:.4f}, R={metrics['recall']}")

        plot_confusion_matrix(metrics["confusion_matrix"], fig_dir / f"fig_confusion_matrix_{name}")
        plot_bootstrap(ci, fig_dir / f"fig_bootstrap_ci_{name}")
        plot_per_class_metrics(metrics, fig_dir / f"fig_per_class_metrics_{name}")

        if name == "patient_val_selected":
            selected_rows_for_gradcam = rows
            selected_y, selected_probs, selected_pids, selected_nframes = y_true, probs, pids, n_frames
            plot_roc_pr(y_true, probs, fig_dir)

    write_csv(analysis_dir / "metrics_summary.csv", metric_rows)
    save_json(out_dir / "test_results.json", final)

    if selected_rows_for_gradcam is not None:
        cases = select_gradcam_patients(
            selected_rows_for_gradcam,
            n_correct_per_class=args.gradcam_correct_per_class,
            n_errors=args.gradcam_errors,
        )
        save_json(gradcam_dir / "selected_cases.json", cases)
        manifest = generate_gradcam_cases(
            model, os.path.join(args.data_dir, "test"), cases, gradcam_dir,
            args.img_size, device)
        log(f"Grad-CAM cases: {len(manifest)} images saved to {gradcam_dir}")

    log("Done.")


if __name__ == "__main__":
    main()
