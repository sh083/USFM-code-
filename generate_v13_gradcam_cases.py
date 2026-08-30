#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Grad-CAM visualizations for V13-REPRO-CLEAN correct and error cases.

Default target model:
  checkpoints/heart_3class_v12_20260425_135106/convnext_base_best.pth

Default result dir:
  checkpoints/heart_3class_v13_repro_clean_20260620_230045

Outputs:
  <result_dir>/gradcam_cases/
    - manifest.csv
    - index.html
    - correct_<class>/...
    - errors/...

This script does not train or tune. It is for qualitative paper figures and
error analysis only.
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


CLASS_NAMES = ["Normal", "Simple", "Complex"]
CLASS_DIRS = ["normal717", "simple718", "complex702"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_training_module(script_path: str):
    spec = importlib.util.spec_from_file_location("v13_repro_clean", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import training module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_convnext_model(module, checkpoint_path: str, device: torch.device):
    model = module.ConvNeXtModel(num_classes=3).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    return model, missing, unexpected


def read_csv(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def patient_id_to_dir(data_dir: str, patient_id: str) -> str:
    class_dir, patient_folder = patient_id.split("_", 1)
    path = os.path.join(data_dir, class_dir, patient_folder)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Patient folder not found for {patient_id}: {path}")
    return path


def list_patient_images(data_dir: str, patient_id: str):
    pdir = patient_id_to_dir(data_dir, patient_id)
    paths = []
    for name in sorted(os.listdir(pdir)):
        path = os.path.join(pdir, name)
        if os.path.isfile(path) and Path(name).suffix.lower() in IMG_EXTS:
            paths.append(path)
    return paths


def pil_to_tensor(image: Image.Image, img_size: int):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image.convert("RGB"))


def tensor_to_uint8_image(tensor: torch.Tensor):
    x = tensor.detach().cpu() * STD + MEAN
    x = torch.clamp(x, 0, 1)
    arr = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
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

    def __call__(self, image_tensor: torch.Tensor, target_class: int):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0]
        score = logits[0, int(target_class)]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        acts = self.activations[0]
        grads = self.gradients[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / torch.clamp(cam.max(), min=1e-8)
        return cam.detach().cpu().numpy(), probs.detach().cpu().numpy()


def heatmap_to_rgb(cam: np.ndarray):
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.clip(cam, 0, 1)
    # Compact jet-like colormap without requiring matplotlib.
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def make_overlay(image: Image.Image, cam: np.ndarray, alpha=0.42):
    base = image.convert("RGB")
    heat = Image.fromarray(heatmap_to_rgb(cam)).resize(base.size, Image.BILINEAR)
    return Image.blend(base, heat, alpha=float(alpha))


def add_caption(image: Image.Image, caption: str):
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


def make_triptych(original: Image.Image, heat: Image.Image, overlay: Image.Image, caption: str):
    original = original.convert("RGB")
    heat = heat.convert("RGB").resize(original.size)
    overlay = overlay.convert("RGB").resize(original.size)
    gap = 8
    w = original.width * 3 + gap * 2
    h = original.height
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(heat, (original.width + gap, 0))
    canvas.paste(overlay, ((original.width + gap) * 2, 0))
    return add_caption(canvas, caption)


@torch.no_grad()
def score_images(model, image_paths, img_size, device):
    rows = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        x = pil_to_tensor(image, img_size).to(device)
        logits = model(x.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        rows.append({
            "path": path,
            "probs": probs,
            "pred": int(np.argmax(probs)),
            "confidence": float(np.max(probs)),
        })
    return rows


def select_cases(result_dir: str, n_correct_per_class: int, n_errors: int):
    pred_path = os.path.join(result_dir, "paper_analysis", "patient_predictions_val_strategy.csv")
    hard_path = os.path.join(result_dir, "paper_analysis", "hard_cases_val_strategy.csv")
    preds = read_csv(pred_path)
    hard = read_csv(hard_path)

    cases = []
    for c, class_name in enumerate(CLASS_NAMES):
        rows = [
            r for r in preds
            if int(r["true_label"]) == c and int(r["correct"]) == 1
        ]
        rows = sorted(rows, key=lambda r: float(r["confidence"]), reverse=True)
        for r in rows[:n_correct_per_class]:
            cases.append({
                "group": f"correct_{class_name}",
                "patient_id": r["patient_id"],
                "true_label": int(r["true_label"]),
                "pred_label": int(r["pred_label"]),
                "confidence": float(r["confidence"]),
                "targets": [int(r["pred_label"])],
            })

    # Prioritize Complex->Simple and Simple->Complex because they are the
    # dominant clinically meaningful residual errors.
    hard = sorted(
        hard,
        key=lambda r: (
            0 if (r["true_class"], r["pred_class"]) in [("Complex", "Simple"), ("Simple", "Complex")] else 1,
            -float(r["confidence"]),
        ),
    )
    for r in hard[:n_errors]:
        true_label = int(r["true_label"])
        pred_label = int(r["pred_label"])
        cases.append({
            "group": f"error_{r['true_class']}_to_{r['pred_class']}",
            "patient_id": r["patient_id"],
            "true_label": true_label,
            "pred_label": pred_label,
            "confidence": float(r["confidence"]),
            "targets": sorted(set([true_label, pred_label])),
        })
    return cases


def safe_name(text: str):
    return "".join(ch if ch.isalnum() or ch in ["-", "_", "."] else "_" for ch in text)


def build_html(out_dir: str, manifest_rows):
    html_path = os.path.join(out_dir, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>V13 Grad-CAM Cases</title>")
        f.write("<style>body{font-family:Arial,sans-serif} img{max-width:100%;border:1px solid #ddd} .case{margin:18px 0}</style>")
        f.write("</head><body>")
        f.write("<h1>V13-REPRO-CLEAN Grad-CAM Cases</h1>")
        for row in manifest_rows:
            rel = os.path.relpath(row["output_path"], out_dir)
            title = f"{row['group']} | {row['patient_id']} | true={row['true_class']} pred={row['pred_class']} target={row['target_class']}"
            f.write("<div class='case'>")
            f.write(f"<h3>{html.escape(title)}</h3>")
            f.write(f"<p>{html.escape(row['image_path'])}</p>")
            f.write(f"<img src='{html.escape(rel)}'>")
            f.write("</div>")
        f.write("</body></html>")
    return html_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="checkpoints/heart_3class_v13_repro_clean_20260620_230045")
    parser.add_argument("--data_dir", default="datasets/heart_split 2/test")
    parser.add_argument("--training_script", default="train_heart_sci_level_v13_repro_clean.py")
    parser.add_argument("--checkpoint", default="checkpoints/heart_3class_v12_20260425_135106/convnext_base_best.pth")
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--max_frames_per_patient", type=int, default=3)
    parser.add_argument("--n_correct_per_class", type=int, default=4)
    parser.add_argument("--n_errors", type=int, default=18)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    out_dir = os.path.join(args.result_dir, "gradcam_cases")
    os.makedirs(out_dir, exist_ok=True)

    module = load_training_module(args.training_script)
    model, missing, unexpected = load_convnext_model(module, args.checkpoint, device)
    print(f"Loaded ConvNeXt checkpoint: {args.checkpoint}")
    print(f"missing={len(missing)}, unexpected={len(unexpected)}, device={device}")

    target_layer = model.cbam4
    gradcam = GradCAM(model, target_layer)
    cases = select_cases(args.result_dir, args.n_correct_per_class, args.n_errors)
    manifest = []

    try:
        for case in cases:
            patient_id = case["patient_id"]
            image_paths = list_patient_images(args.data_dir, patient_id)
            if not image_paths:
                print(f"Warning: no images for {patient_id}")
                continue
            scored = score_images(model, image_paths, args.img_size, device)
            # For a patient-level case, choose frames that the single ConvNeXt
            # model considers most informative for its predicted class.
            scored = sorted(scored, key=lambda r: r["confidence"], reverse=True)
            for frame_rank, item in enumerate(scored[:args.max_frames_per_patient], 1):
                image_path = item["path"]
                original = Image.open(image_path).convert("RGB").resize((args.img_size, args.img_size))
                tensor = pil_to_tensor(Image.open(image_path).convert("RGB"), args.img_size).to(device)

                for target_class in case["targets"]:
                    cam, probs = gradcam(tensor, target_class)
                    heat = Image.fromarray(heatmap_to_rgb(cam)).resize(original.size, Image.BILINEAR)
                    overlay = make_overlay(original, cam)
                    caption = (
                        f"{case['group']} | {patient_id} | "
                        f"true={CLASS_NAMES[case['true_label']]} pred={CLASS_NAMES[case['pred_label']]} | "
                        f"CAM target={CLASS_NAMES[target_class]} | "
                        f"pN={probs[0]:.2f} pS={probs[1]:.2f} pC={probs[2]:.2f}"
                    )
                    triptych = make_triptych(original, heat, overlay, caption)

                    group_dir = os.path.join(out_dir, safe_name(case["group"]))
                    os.makedirs(group_dir, exist_ok=True)
                    stem = safe_name(Path(image_path).stem[-40:])
                    out_name = f"{safe_name(patient_id)}_frame{frame_rank}_target-{CLASS_NAMES[target_class]}_{stem}.jpg"
                    out_path = os.path.join(group_dir, out_name)
                    triptych.save(out_path, quality=92)

                    manifest.append({
                        "group": case["group"],
                        "patient_id": patient_id,
                        "true_class": CLASS_NAMES[case["true_label"]],
                        "pred_class": CLASS_NAMES[case["pred_label"]],
                        "target_class": CLASS_NAMES[target_class],
                        "frame_rank": frame_rank,
                        "image_path": image_path,
                        "output_path": out_path,
                        "p_normal": float(probs[0]),
                        "p_simple": float(probs[1]),
                        "p_complex": float(probs[2]),
                    })
                    print(f"Saved {out_path}")
    finally:
        gradcam.close()

    write_csv(os.path.join(out_dir, "manifest.csv"), manifest)
    html_path = build_html(out_dir, manifest)
    print("=" * 80)
    print(f"Saved {len(manifest)} Grad-CAM panels")
    print(f"Manifest: {os.path.join(out_dir, 'manifest.csv')}")
    print(f"HTML: {html_path}")


if __name__ == "__main__":
    main()
