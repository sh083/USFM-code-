#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Occlusion sensitivity evaluation for V13-REPRO-CLEAN.

Purpose:
  Test whether the patient-level V13 ensemble depends on non-anatomical
  ultrasound UI regions such as top text, right thumbnails, or edge scales.

Default input:
  checkpoints/heart_3class_v13_repro_clean_20260620_230045/test_results.json
  checkpoints/heart_3class_v13_repro_clean_20260620_230045/val_selected_strategy.json

Default output:
  checkpoints/heart_3class_v13_repro_clean_20260620_230045/occlusion_sensitivity/
    - occlusion_metrics.csv
    - occlusion_metrics.json
    - occlusion_delta.csv

Notes:
  - This script does not train or tune anything.
  - It re-evaluates the fixed 8-model V13 whitelist under several image masks.
  - It reports both patient mean and the validation-selected patient strategy.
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
from PIL import Image, ImageDraw
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


CLASS_NAMES = ["Normal", "Simple", "Complex"]
CLASS_TO_IDX = {"normal717": 0, "simple718": 1, "complex702": 2}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


OCCLUSION_PRESETS = {
    "none": [],
    "top_text": [("rect_frac", 0.0, 0.0, 1.0, 0.13)],
    "right_thumbnails": [("rect_frac", 0.76, 0.0, 1.0, 1.0)],
    "left_edge_scale": [("rect_frac", 0.0, 0.0, 0.10, 1.0)],
    "bottom_bar": [("rect_frac", 0.0, 0.88, 1.0, 1.0)],
    "top_right": [
        ("rect_frac", 0.0, 0.0, 1.0, 0.13),
        ("rect_frac", 0.76, 0.0, 1.0, 1.0),
    ],
    "all_ui_edges": [
        ("rect_frac", 0.0, 0.0, 1.0, 0.13),
        ("rect_frac", 0.76, 0.0, 1.0, 1.0),
        ("rect_frac", 0.0, 0.0, 0.10, 1.0),
        ("rect_frac", 0.0, 0.88, 1.0, 1.0),
    ],
    "center_anatomy_control": [("rect_frac", 0.22, 0.20, 0.72, 0.82)],
}


def load_training_module(script_path: str):
    spec = importlib.util.spec_from_file_location("v13_repro_clean", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import training module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def load_model(module, item, device):
    arch = item["arch"]
    path = item["path"]
    if arch == "resnet50":
        model = module.ResNet50Model(num_classes=3).to(device)
    elif arch == "convnext_base":
        model = module.ConvNeXtModel(num_classes=3).to(device)
    elif arch == "efficientnet_v2_s":
        model = module.EfficientNetV2Model(num_classes=3).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    return model, missing, unexpected


def collect_samples(data_dir):
    samples = []
    for class_dir, label in CLASS_TO_IDX.items():
        root = os.path.join(data_dir, class_dir)
        if not os.path.isdir(root):
            raise FileNotFoundError(root)
        for patient_folder in sorted(os.listdir(root)):
            pdir = os.path.join(root, patient_folder)
            if not os.path.isdir(pdir):
                continue
            patient_id = f"{class_dir}_{patient_folder}"
            for fname in sorted(os.listdir(pdir)):
                path = os.path.join(pdir, fname)
                if os.path.isfile(path) and Path(fname).suffix.lower() in IMG_EXTS:
                    samples.append((path, label, patient_id))
    return samples


def apply_occlusion(image: Image.Image, preset_name: str, fill="black"):
    image = image.convert("RGB")
    rules = OCCLUSION_PRESETS[preset_name]
    if not rules:
        return image
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    fill_color = (0, 0, 0) if fill == "black" else tuple(int(x) for x in ImageStat.Stat(out).mean[:3])
    for rule in rules:
        _, x0, y0, x1, y1 = rule
        box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        draw.rectangle(box, fill=fill_color)
    return out


class OcclusionTTADataset(Dataset):
    def __init__(self, samples, img_size=448, occlusion="none", use_tta=True):
        self.samples = samples
        self.img_size = int(img_size)
        self.occlusion = occlusion
        self.use_tta = bool(use_tta)

    def __len__(self):
        return len(self.samples)

    def _base_variants(self, image):
        s = self.img_size
        variants = [
            image.resize((s, s), Image.BILINEAR),
        ]
        if self.use_tta:
            variants.extend([
                image.resize((s, s), Image.BILINEAR).transpose(Image.FLIP_LEFT_RIGHT),
                transforms.CenterCrop(s)(image.resize((s + 32, s + 32), Image.BILINEAR)),
                transforms.CenterCrop(s)(image.resize((s + 64, s + 64), Image.BILINEAR)),
                image.resize((s, s), Image.BILINEAR).transpose(Image.FLIP_TOP_BOTTOM),
            ])
        return variants

    def __getitem__(self, idx):
        path, label, patient_id = self.samples[idx]
        image = Image.open(path).convert("RGB")
        tensors = []
        for variant in self._base_variants(image):
            variant = apply_occlusion(variant, self.occlusion)
            tensor = transforms.ToTensor()(variant)
            tensor = NORM(tensor)
            tensors.append(tensor)
        return torch.stack(tensors), int(label), patient_id


@torch.no_grad()
def evaluate_model(model, dataset, device, batch_size=6, num_workers=4):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    labels_all, probs_all, pids_all = [], [], []
    for images_stack, labels, patient_ids in loader:
        b, n_aug, c, h, w = images_stack.shape
        images = images_stack.view(b * n_aug, c, h, w).to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).view(b, n_aug, -1).mean(dim=1)
        labels_all.extend(labels.numpy().tolist())
        probs_all.extend(probs.detach().cpu().numpy())
        pids_all.extend(list(patient_ids))
    probs_all = normalize_probs(np.asarray(probs_all))
    preds = np.argmax(probs_all, axis=1)
    return np.asarray(labels_all), probs_all, preds, pids_all


def weighted_average(all_model_probs, weights):
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    stacked = np.stack(all_model_probs, axis=0)
    return np.tensordot(weights, stacked, axes=(0, 0))


def aggregate_patient(labels, probs, patient_ids, strategy="mean", class_bias=None,
                      top_k_ratio=0.33, confidence_power=2.0, softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_data[str(pid)]["labels"].append(int(y))
        patient_data[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    pids, y_true, p_probs = [], [], []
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
            # Match V13 exactly.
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

        pids.append(pid)
        y_true.append(y)
        p_probs.append(p)
    return np.asarray(pids, dtype=object), np.asarray(y_true, dtype=np.int64), normalize_probs(np.asarray(p_probs))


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
        auc_per = [roc_auc_score((y_true == c).astype(int), probs[:, c]) for c in range(3)]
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


def row_from_metrics(occlusion, setting, metrics, baseline=None):
    row = {
        "occlusion": occlusion,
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


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) if rows else []
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="checkpoints/heart_3class_v13_repro_clean_20260620_230045")
    parser.add_argument("--data_dir", default="datasets/heart_split 2/test")
    parser.add_argument("--training_script", default="train_heart_sci_level_v13_repro_clean.py")
    parser.add_argument("--occlusions", default="none,top_text,right_thumbnails,left_edge_scale,bottom_bar,top_right,all_ui_edges,center_anatomy_control")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--max_models", type=int, default=0,
                        help="Debug only: evaluate first N models. Default 0 means all models.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    module = load_training_module(args.training_script)

    with open(os.path.join(args.result_dir, "test_results.json"), "r", encoding="utf-8") as f:
        test_results = json.load(f)
    with open(os.path.join(args.result_dir, "val_selected_strategy.json"), "r", encoding="utf-8") as f:
        strategy = json.load(f)

    manifest = test_results["checkpoint_manifest"]
    model_weights = np.asarray(test_results["model_weights"], dtype=np.float64)
    if args.max_models and args.max_models > 0:
        manifest = manifest[:args.max_models]
        model_weights = model_weights[:args.max_models]
    model_weights = model_weights / model_weights.sum()

    print(f"Device: {device}")
    print(f"Loading {len(manifest)} models...")
    models = []
    for i, item in enumerate(manifest, 1):
        model, missing, unexpected = load_model(module, item, device)
        models.append(model)
        print(f"  {i}. {item['name']} missing={len(missing)} unexpected={len(unexpected)} weight={model_weights[i-1]:.4f}")

    samples = collect_samples(args.data_dir)
    print(f"Collected {len(samples)} frame samples from {args.data_dir}")

    out_dir = os.path.join(args.result_dir, "occlusion_sensitivity")
    os.makedirs(out_dir, exist_ok=True)
    occlusions = [x.strip() for x in args.occlusions.split(",") if x.strip()]

    all_results = {}
    rows = []
    baseline_default = None
    baseline_strategy = None

    for occ in occlusions:
        if occ not in OCCLUSION_PRESETS:
            raise ValueError(f"Unknown occlusion preset: {occ}")
        print("=" * 80)
        print(f"Occlusion: {occ}")
        dataset = OcclusionTTADataset(samples, img_size=args.img_size, occlusion=occ, use_tta=not args.no_tta)

        model_probs = []
        ens_labels = ens_pids = None
        for i, model in enumerate(models, 1):
            labels, probs, preds, pids = evaluate_model(
                model,
                dataset,
                device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            model_probs.append(probs)
            if ens_labels is None:
                ens_labels = labels
                ens_pids = pids
            print(f"  model {i}/{len(models)} done")

        ens_probs = weighted_average(model_probs, model_weights)
        _, y_default, p_default = aggregate_patient(ens_labels, ens_probs, ens_pids, strategy="mean")
        _, y_strategy, p_strategy = aggregate_patient(
            ens_labels,
            ens_probs,
            ens_pids,
            strategy=strategy["raw_strategy"],
            class_bias=strategy["bias"],
            top_k_ratio=strategy.get("top_k_ratio", 0.33),
        )
        m_default = compute_metrics(y_default, p_default)
        m_strategy = compute_metrics(y_strategy, p_strategy)
        all_results[occ] = {
            "default_patient_mean": m_default,
            "validation_selected_strategy": m_strategy,
        }

        if occ == "none":
            baseline_default = m_default
            baseline_strategy = m_strategy

        rows.append(row_from_metrics(occ, "default_patient_mean", m_default, baseline_default))
        rows.append(row_from_metrics(occ, "validation_selected_strategy", m_strategy, baseline_strategy))
        print(f"  default: Acc={m_default['accuracy']:.4f}, F1={m_default['macro_f1']:.4f}, AUC={m_default['macro_auc']:.4f}, R={m_default['recall']}")
        print(f"  strategy: Acc={m_strategy['accuracy']:.4f}, F1={m_strategy['macro_f1']:.4f}, AUC={m_strategy['macro_auc']:.4f}, R={m_strategy['recall']}")

    with open(os.path.join(out_dir, "occlusion_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "result_dir": args.result_dir,
            "data_dir": args.data_dir,
            "use_tta": not args.no_tta,
            "strategy": strategy,
            "occlusion_presets": OCCLUSION_PRESETS,
            "results": all_results,
        }, f, ensure_ascii=False, indent=2)

    write_csv(os.path.join(out_dir, "occlusion_metrics.csv"), rows)
    write_csv(os.path.join(out_dir, "occlusion_delta.csv"), rows)
    print("=" * 80)
    print(f"Saved occlusion analysis to: {out_dir}")


if __name__ == "__main__":
    main()
