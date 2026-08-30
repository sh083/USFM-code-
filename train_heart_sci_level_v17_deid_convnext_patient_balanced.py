#!/usr/bin/env python3
"""V17 de-identified fetal echocardiography training.

Primary workflow:
  1. ConvNeXt-Base only, trained from ImageNet initialization.
  2. Aspect-ratio preserving letterbox preprocessing.
  3. Patient-balanced frame sampling and patient-level model selection.
  4. Optional patient-level MIL with attention pooling over 8-16 frames.
  5. Three-seed reporting with patient bootstrap confidence intervals.

The script never loads an external validation cohort. Hyperparameters and
checkpoints are selected exclusively on the internal validation split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.models import ConvNeXt_Base_Weights, convnext_base
from torchvision.transforms import InterpolationMode


CLASS_DIRS = ("normal717", "simple718", "complex702")
CLASS_NAMES = ("Normal", "Simple", "Complex")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FrameRecord:
    path: str
    label: int
    patient_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_top_only_all_frames_v1"
        ),
    )
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--mode", choices=("frame", "mil"), default="frame")
    parser.add_argument("--img_size", type=int, choices=(448, 512), default=448)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--encoder_lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--simple_alpha", type=float, default=1.10)
    parser.add_argument("--frames_per_patient_epoch", type=int, default=8)
    parser.add_argument("--frames_per_patient", type=int, default=12)
    parser.add_argument("--mil_frame_chunk", type=int, default=2)
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--hierarchical_weight", type=float, default=0.25)
    parser.add_argument("--frame_checkpoint", default=None)
    parser.add_argument(
        "--train_encoder_in_mil",
        action="store_true",
        help="MIL defaults to a frozen frame encoder to fit 12 GB GPUs.",
    )
    parser.add_argument("--tta_hflip", action="store_true")
    parser.add_argument("--bootstrap_repeats", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip_test",
        action="store_true",
        help="Use for the 448-vs-512 development comparison.",
    )
    args = parser.parse_args()
    if not 8 <= args.frames_per_patient <= 16:
        parser.error("--frames_per_patient must be between 8 and 16")
    if args.mil_frame_chunk < 1:
        parser.error("--mil_frame_chunk must be positive")
    if args.mode == "mil" and not args.frame_checkpoint:
        parser.error("MIL requires --frame_checkpoint from a stable V17 frame run")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def scan_split(data_dir: Path, split: str) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    for label, class_name in enumerate(CLASS_DIRS):
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for patient_dir in sorted(path for path in class_dir.iterdir() if path.is_dir()):
            # The pseudonym itself is the cross-split identity. Do not include
            # the class name, otherwise a duplicated patient with a changed
            # class folder could evade the leakage audit.
            patient_id = patient_dir.name
            images = sorted(
                path for path in patient_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not images:
                raise RuntimeError(f"Patient has no images: {patient_dir}")
            records.extend(FrameRecord(str(path), label, patient_id) for path in images)
    return records


def audit_splits(records_by_split: dict[str, list[FrameRecord]]) -> dict:
    patient_sets = {
        split: {record.patient_id for record in records}
        for split, records in records_by_split.items()
    }
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(patient_sets[left] & patient_sets[right])
        overlaps[f"{left}_{right}"] = overlap
        if overlap:
            raise RuntimeError(f"Patient leakage between {left} and {right}: {overlap[:5]}")
    report = {"overlaps": overlaps, "splits": {}}
    for split, records in records_by_split.items():
        patient_labels = {}
        for record in records:
            old = patient_labels.setdefault(record.patient_id, record.label)
            if old != record.label:
                raise RuntimeError(f"Conflicting labels: {record.patient_id}")
        report["splits"][split] = {
            "frames": len(records),
            "patients": len(patient_labels),
            "frame_class_counts": dict(Counter(r.label for r in records)),
            "patient_class_counts": dict(Counter(patient_labels.values())),
        }
    return report


class Letterbox:
    """Resize without geometric distortion, then center-pad to a square."""

    def __init__(self, size: int, fill: int = 0):
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = min(self.size / width, self.size / height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), color=(self.fill,) * 3)
        canvas.paste(image, ((self.size - new_width) // 2, (self.size - new_height) // 2))
        return canvas


def build_transform(img_size: int, train: bool):
    operations = []
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=8,
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                ),
                # No vertical flip, random grayscale, hue jitter, or strong color changes.
                transforms.ColorJitter(brightness=0.18, contrast=0.18),
            ]
        )
    operations.extend(
        [
            Letterbox(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


class FrameDataset(Dataset):
    def __init__(self, records: list[FrameRecord], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as source:
            image = source.convert("RGB")
        return self.transform(image), record.label, record.patient_id, record.path


class PatientBalancedSampler(Sampler[int]):
    """Give every patient the same number of sampled frames per epoch."""

    def __init__(self, records: list[FrameRecord], frames_per_patient: int, seed: int):
        self.frames_per_patient = frames_per_patient
        self.seed = seed
        self.epoch = 0
        patient_to_indices: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            patient_to_indices[record.patient_id].append(index)
        self.patient_to_indices = dict(patient_to_indices)
        self.patient_ids = sorted(self.patient_to_indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.patient_ids) * self.frames_per_patient

    def __iter__(self) -> Iterable[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        patients = list(self.patient_ids)
        rng.shuffle(patients)
        selected = []
        for patient_id in patients:
            candidates = self.patient_to_indices[patient_id]
            replace = len(candidates) < self.frames_per_patient
            selected.extend(
                rng.choice(candidates, self.frames_per_patient, replace=replace).tolist()
            )
        return iter(selected)


class PatientDataset(Dataset):
    def __init__(
        self,
        records: list[FrameRecord],
        transform,
        frames_per_patient: int,
        train: bool,
        seed: int,
    ):
        grouped: dict[str, list[FrameRecord]] = defaultdict(list)
        for record in records:
            grouped[record.patient_id].append(record)
        self.groups = [(pid, sorted(items, key=lambda x: x.path)) for pid, items in grouped.items()]
        self.groups.sort(key=lambda x: x[0])
        self.transform = transform
        self.frames_per_patient = frames_per_patient
        self.train = train
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.groups)

    def _indices(self, count: int, index: int) -> np.ndarray:
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + index)
            return rng.choice(count, self.frames_per_patient, replace=count < self.frames_per_patient)
        if count >= self.frames_per_patient:
            return np.linspace(0, count - 1, self.frames_per_patient).round().astype(int)
        return np.resize(np.arange(count), self.frames_per_patient)

    def __getitem__(self, index: int):
        patient_id, records = self.groups[index]
        images = []
        for frame_index in self._indices(len(records), index):
            with Image.open(records[int(frame_index)].path) as source:
                image = source.convert("RGB")
            images.append(self.transform(image))
        return torch.stack(images), records[0].label, patient_id


class ConvNeXtEncoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = convnext_base(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.feature_dim = 1024

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        features = self.avgpool(features)
        features = self.norm(features)
        return torch.flatten(features, 1)


class MultiTaskHeads(nn.Module):
    def __init__(self, feature_dim: int = 1024):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(0.35),
            nn.Linear(feature_dim, 384),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.three_class = nn.Linear(384, 3)
        self.chd_binary = nn.Linear(384, 1)
        self.simple_complex = nn.Linear(384, 2)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.shared(features)
        return {
            "logits": self.three_class(hidden),
            "chd_logits": self.chd_binary(hidden).squeeze(1),
            "complexity_logits": self.simple_complex(hidden),
        }


class FrameClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ConvNeXtEncoder(pretrained=True)
        self.heads = MultiTaskHeads(self.encoder.feature_dim)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.heads(self.encoder(images))


class AttentionMILClassifier(nn.Module):
    def __init__(self, train_encoder: bool, frame_chunk: int):
        super().__init__()
        self.encoder = ConvNeXtEncoder(pretrained=False)
        self.train_encoder = train_encoder
        self.frame_chunk = frame_chunk
        self.attention = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.heads = MultiTaskHeads(self.encoder.feature_dim)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size, frames = images.shape[:2]
        flat = images.flatten(0, 1)
        if self.train_encoder:
            features = torch.cat(
                [self.encoder(chunk) for chunk in flat.split(self.frame_chunk)], dim=0
            )
        else:
            with torch.no_grad():
                features = torch.cat(
                    [self.encoder(chunk) for chunk in flat.split(self.frame_chunk)], dim=0
                )
        features = features.view(batch_size, frames, -1)
        attention = torch.softmax(self.attention(features).squeeze(-1), dim=1)
        pooled = torch.sum(features * attention.unsqueeze(-1), dim=1)
        output = self.heads(pooled)
        output["attention"] = attention
        return output


class FocalCrossEntropy(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float, smoothing: float):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.smoothing)
        probabilities = torch.softmax(logits, dim=1)
        pt = probabilities.gather(1, targets[:, None]).squeeze(1)
        weights = self.alpha[targets] * (1.0 - pt).pow(self.gamma)
        return (weights * ce).mean()


def compute_loss(
    output: dict[str, torch.Tensor],
    targets: torch.Tensor,
    criterion: nn.Module,
    hierarchical: bool,
    hierarchical_weight: float,
) -> torch.Tensor:
    loss = criterion(output["logits"], targets)
    if not hierarchical:
        return loss
    chd_targets = (targets > 0).float()
    chd_loss = F.binary_cross_entropy_with_logits(output["chd_logits"], chd_targets)
    chd_mask = targets > 0
    if chd_mask.any():
        complexity_targets = targets[chd_mask] - 1
        complexity_loss = F.cross_entropy(
            output["complexity_logits"][chd_mask], complexity_targets
        )
    else:
        complexity_loss = loss.new_zeros(())
    return loss + hierarchical_weight * (chd_loss + complexity_loss)


def patient_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2], zero_division=0
    )
    one_hot = np.eye(3)[labels]
    try:
        auc_per_class = roc_auc_score(one_hot, probabilities, average=None)
        macro_auc = float(np.mean(auc_per_class))
    except ValueError:
        auc_per_class = np.full(3, np.nan)
        macro_auc = float("nan")
    macro_f1 = float(np.mean(f1))
    minimum_recall = float(np.min(recall))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "precision": precision,
        "recall": recall,
        "f1_per_class": f1,
        "auc_per_class": auc_per_class,
        "support": support,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]),
        "min_recall": minimum_recall,
        "selection_score": 0.7 * macro_f1 + 0.3 * minimum_recall,
    }


def aggregate_frames(
    labels: list[int], patient_ids: list[str], probabilities: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    grouped_labels = {}
    for label, patient_id, probability in zip(labels, patient_ids, probabilities):
        grouped_probs[patient_id].append(probability)
        old = grouped_labels.setdefault(patient_id, label)
        if old != label:
            raise RuntimeError(f"Conflicting patient labels: {patient_id}")
    ordered = sorted(grouped_probs)
    y_true = np.asarray([grouped_labels[pid] for pid in ordered], dtype=np.int64)
    y_prob = np.stack([np.mean(grouped_probs[pid], axis=0) for pid in ordered])
    return np.asarray(ordered), y_true, y_prob


@torch.no_grad()
def evaluate_frame_model(model, loader, device, tta_hflip: bool = False):
    model.eval()
    labels: list[int] = []
    patient_ids: list[str] = []
    paths: list[str] = []
    probabilities: list[np.ndarray] = []
    for images, targets, batch_patient_ids, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)["logits"]
        probs = torch.softmax(logits, dim=1)
        if tta_hflip:
            flipped = torch.flip(images, dims=(-1,))
            probs = 0.5 * (probs + torch.softmax(model(flipped)["logits"], dim=1))
        labels.extend(targets.numpy().tolist())
        patient_ids.extend(batch_patient_ids)
        paths.extend(batch_paths)
        probabilities.extend(probs.cpu().numpy())
    patient_id_array, patient_y, patient_prob = aggregate_frames(
        labels, patient_ids, probabilities
    )
    frame_y = np.asarray(labels, dtype=np.int64)
    frame_prob = np.stack(probabilities)
    return {
        "patient_ids": patient_id_array,
        "patient_y": patient_y,
        "patient_prob": patient_prob,
        "patient_metrics": patient_metrics(patient_y, patient_prob),
        "frame_y": frame_y,
        "frame_prob": frame_prob,
        "frame_metrics": patient_metrics(frame_y, frame_prob),
        "frame_paths": np.asarray(paths),
    }


@torch.no_grad()
def evaluate_mil_model(model, loader, device):
    model.eval()
    labels, patient_ids, probabilities = [], [], []
    for images, targets, batch_patient_ids in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images)["logits"], dim=1)
        labels.extend(targets.numpy().tolist())
        patient_ids.extend(batch_patient_ids)
        probabilities.extend(probs.cpu().numpy())
    labels_array = np.asarray(labels, dtype=np.int64)
    probabilities_array = np.stack(probabilities)
    return {
        "patient_ids": np.asarray(patient_ids),
        "patient_y": labels_array,
        "patient_prob": probabilities_array,
        "patient_metrics": patient_metrics(labels_array, probabilities_array),
    }


def train_epoch(
    model,
    loader,
    optimizer,
    scaler,
    criterion,
    device,
    args,
    epoch: int,
) -> tuple[float, float]:
    model.train()
    if args.mode == "mil" and not args.train_encoder_in_mil:
        model.encoder.eval()
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    correct = 0
    total = 0
    for step, batch in enumerate(loader):
        images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device)
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            output = model(images)
            loss = compute_loss(
                output,
                targets,
                criterion,
                args.hierarchical,
                args.hierarchical_weight,
            )
            scaled_loss = loss / args.grad_accum
        scaler.scale(scaled_loss).backward()
        if (step + 1) % args.grad_accum == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach()) * targets.size(0)
        correct += int((output["logits"].argmax(1) == targets).sum())
        total += targets.size(0)
    return total_loss / total, correct / total


def build_optimizer(model, args):
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    encoder_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_ids
    ]
    groups = []
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": args.encoder_lr})
    groups.append({"params": head_parameters, "lr": args.head_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def build_scheduler(optimizer, args):
    def multiplier(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / max(1, args.warmup_epochs)
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def load_frame_encoder(model: AttentionMILClassifier, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"]
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Frame encoder mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )


def build_loaders(records_by_split, args, seed):
    train_transform = build_transform(args.img_size, train=True)
    eval_transform = build_transform(args.img_size, train=False)
    common = {
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
    }
    if args.mode == "frame":
        train_dataset = FrameDataset(records_by_split["train"], train_transform)
        train_sampler = PatientBalancedSampler(
            records_by_split["train"], args.frames_per_patient_epoch, seed
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=train_sampler,
            drop_last=True,
            **common,
        )
        val_loader = DataLoader(
            FrameDataset(records_by_split["val"], eval_transform),
            batch_size=args.batch_size,
            shuffle=False,
            **common,
        )
        test_loader = DataLoader(
            FrameDataset(records_by_split["test"], eval_transform),
            batch_size=args.batch_size,
            shuffle=False,
            **common,
        )
    else:
        train_dataset = PatientDataset(
            records_by_split["train"], train_transform,
            args.frames_per_patient, True, seed
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            **common,
        )
        val_loader = DataLoader(
            PatientDataset(
                records_by_split["val"], eval_transform,
                args.frames_per_patient, False, seed
            ),
            batch_size=args.batch_size,
            shuffle=False,
            **common,
        )
        test_loader = DataLoader(
            PatientDataset(
                records_by_split["test"], eval_transform,
                args.frames_per_patient, False, seed
            ),
            batch_size=args.batch_size,
            shuffle=False,
            **common,
        )
    return train_loader, val_loader, test_loader


def make_model(args):
    if args.mode == "frame":
        return FrameClassifier()
    model = AttentionMILClassifier(
        train_encoder=args.train_encoder_in_mil,
        frame_chunk=args.mil_frame_chunk,
    )
    load_frame_encoder(model, args.frame_checkpoint)
    if not args.train_encoder_in_mil:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    return model


def evaluate_for_mode(model, loader, device, args, final: bool = False):
    if args.mode == "frame":
        return evaluate_frame_model(
            model, loader, device, tta_hflip=final and args.tta_hflip
        )
    return evaluate_mil_model(model, loader, device)


def log_metrics(prefix: str, metrics: dict) -> None:
    recall = metrics["recall"]
    print(
        f"{prefix}: score={metrics['selection_score']:.4f} "
        f"F1={metrics['macro_f1']:.4f} AUC={metrics['macro_auc']:.4f} "
        f"Acc={metrics['accuracy']:.4f} minR={metrics['min_recall']:.4f} "
        f"R[N/S/C]={recall[0]:.4f}/{recall[1]:.4f}/{recall[2]:.4f}",
        flush=True,
    )


def train_seed(records_by_split, args, seed, run_dir: Path, device):
    set_seed(seed)
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_path = seed_dir / "best_patient_score.pth"
    last_path = seed_dir / "last.pth"
    history_path = seed_dir / "history.csv"
    train_loader, val_loader, test_loader = build_loaders(records_by_split, args, seed)
    model = make_model(args).to(device)
    criterion = FocalCrossEntropy(
        torch.tensor([1.0, args.simple_alpha, 1.0], device=device),
        args.focal_gamma,
        args.label_smoothing,
    )
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_score, patience_count = 0, -1.0, 0
    history = []
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_score = checkpoint["best_score"]
        patience_count = checkpoint["patience_count"]
        history = checkpoint.get("history", [])
        print(f"Seed {seed}: resumed at epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_loss, train_accuracy = train_epoch(
            model, train_loader, optimizer, scaler, criterion, device, args, epoch
        )
        validation = evaluate_for_mode(model, val_loader, device, args, final=False)
        metrics = validation["patient_metrics"]
        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_patient_score": metrics["selection_score"],
            "val_patient_macro_f1": metrics["macro_f1"],
            "val_patient_macro_auc": metrics["macro_auc"],
            "val_patient_accuracy": metrics["accuracy"],
            "val_normal_recall": metrics["recall"][0],
            "val_simple_recall": metrics["recall"][1],
            "val_complex_recall": metrics["recall"][2],
            "seconds": time.time() - started,
        }
        history.append(row)
        log_metrics(f"seed={seed} epoch={epoch + 1}", metrics)
        if metrics["selection_score"] > best_score:
            best_score = metrics["selection_score"]
            patience_count = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "best_score": best_score,
                    "val_patient_metrics": json_ready(metrics),
                    "seed": seed,
                    "args": vars(args),
                    "selection_formula": "0.7*patient_macro_f1+0.3*minimum_class_recall",
                },
                best_path,
            )
        else:
            patience_count += 1
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "patience_count": patience_count,
                "history": history,
                "seed": seed,
                "args": vars(args),
            },
            last_path,
        )
        with history_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        if patience_count >= args.patience:
            print(f"Seed {seed}: early stop at epoch {epoch + 1}", flush=True)
            break
    del model, optimizer, scheduler, scaler, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_path, test_loader


def save_predictions(path: Path, result: dict) -> None:
    payload = {
        "patient_ids": result["patient_ids"],
        "patient_y": result["patient_y"],
        "patient_prob": result["patient_prob"],
    }
    if "frame_y" in result:
        payload.update(
            {
                "frame_y": result["frame_y"],
                "frame_prob": result["frame_prob"],
                "frame_paths": result["frame_paths"],
            }
        )
    np.savez_compressed(path, **payload)


def bootstrap_ci(
    labels: np.ndarray,
    probabilities: np.ndarray,
    repeats: int,
    seed: int = 3407,
) -> dict:
    rng = np.random.default_rng(seed)
    values = defaultdict(list)
    attempts = 0
    while len(values["macro_f1"]) < repeats:
        attempts += 1
        if attempts > repeats * 5:
            raise RuntimeError("Bootstrap failed to obtain class-complete samples")
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) < 3:
            continue
        metrics = patient_metrics(labels[indices], probabilities[indices])
        values["accuracy"].append(metrics["accuracy"])
        values["macro_f1"].append(metrics["macro_f1"])
        values["macro_auc"].append(metrics["macro_auc"])
        values["min_recall"].append(metrics["min_recall"])
        for index, class_name in enumerate(CLASS_NAMES):
            values[f"{class_name.lower()}_recall"].append(metrics["recall"][index])
    return {
        name: {
            "estimate": float(np.mean(samples)),
            "lower_95": float(np.percentile(samples, 2.5)),
            "upper_95": float(np.percentile(samples, 97.5)),
        }
        for name, samples in values.items()
    }


def summarize_seed_metrics(metrics_by_seed: dict[int, dict]) -> dict:
    scalar_names = ("accuracy", "macro_f1", "macro_auc", "min_recall")
    summary = {}
    for name in scalar_names:
        values = np.asarray([metrics[name] for metrics in metrics_by_seed.values()])
        summary[name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }
    recall = np.stack([metrics["recall"] for metrics in metrics_by_seed.values()])
    summary["recall"] = {
        class_name.lower(): {
            "mean": float(recall[:, index].mean()),
            "std": float(recall[:, index].std(ddof=1)) if len(recall) > 1 else 0.0,
        }
        for index, class_name in enumerate(CLASS_NAMES)
    }
    return summary


def main() -> None:
    args = parse_args()
    if args.run_dir is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        args.run_dir = (
            f"checkpoints/heart_3class_v17_deid_{args.mode}_"
            f"letterbox{args.img_size}_{timestamp}"
        )
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; run_dir={run_dir}", flush=True)
    print("External validation is LOCKED and is not accepted by this script.", flush=True)

    records_by_split = {
        split: scan_split(Path(args.data_dir), split)
        for split in ("train", "val", "test")
    }
    audit = audit_splits(records_by_split)
    with (run_dir / "data_split_audit.json").open("w") as handle:
        json.dump(json_ready(audit), handle, indent=2)
    with (run_dir / "config.json").open("w") as handle:
        json.dump(
            {
                **vars(args),
                "external_validation_locked": True,
                "checkpoint_selection": (
                    "0.7*patient_macro_f1+0.3*minimum_class_recall"
                ),
                "test_used_during_training": False,
                "augmentation": {
                    "vertical_flip": False,
                    "random_grayscale": False,
                    "hue_jitter": False,
                    "brightness": 0.18,
                    "contrast": 0.18,
                    "letterbox": True,
                },
            },
            handle,
            indent=2,
        )

    trained = []
    for seed in args.seeds:
        print(f"\n===== TRAIN SEED {seed} =====", flush=True)
        best_path, _ = train_seed(records_by_split, args, seed, run_dir, device)
        trained.append((seed, best_path))

    if args.skip_test:
        development_report = {}
        for seed, best_path in trained:
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            development_report[str(seed)] = {
                "best_epoch": checkpoint["epoch"],
                "best_selection_score": checkpoint["best_score"],
                "validation_patient_metrics": checkpoint["val_patient_metrics"],
            }
        with (run_dir / "development_validation_only_report.json").open("w") as handle:
            json.dump(json_ready(development_report), handle, indent=2)
        print("Development run complete; test split was not evaluated.", flush=True)
        return

    metrics_by_seed = {}
    results_by_seed = {}
    for seed, best_path in trained:
        print(f"\n===== FINAL INTERNAL TEST SEED {seed} =====", flush=True)
        set_seed(seed)
        _, _, test_loader = build_loaders(records_by_split, args, seed)
        model = make_model(args).to(device)
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        result = evaluate_for_mode(model, test_loader, device, args, final=True)
        metrics_by_seed[seed] = result["patient_metrics"]
        results_by_seed[seed] = result
        log_metrics(f"test seed={seed}", result["patient_metrics"])
        save_predictions(run_dir / f"test_predictions_seed_{seed}.npz", result)
        with (run_dir / f"test_metrics_seed_{seed}.json").open("w") as handle:
            json.dump(json_ready(result["patient_metrics"]), handle, indent=2)
        with (run_dir / f"bootstrap_ci_seed_{seed}.json").open("w") as handle:
            json.dump(
                bootstrap_ci(
                    result["patient_y"], result["patient_prob"],
                    args.bootstrap_repeats, seed=seed,
                ),
                handle,
                indent=2,
            )
        del model, test_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    reference = results_by_seed[args.seeds[0]]
    for seed in args.seeds[1:]:
        candidate = results_by_seed[seed]
        if not np.array_equal(reference["patient_ids"], candidate["patient_ids"]):
            raise RuntimeError("Patient order differs between seeds")
        if not np.array_equal(reference["patient_y"], candidate["patient_y"]):
            raise RuntimeError("Patient labels differ between seeds")
    ensemble_prob = np.mean(
        [results_by_seed[seed]["patient_prob"] for seed in args.seeds], axis=0
    )
    ensemble_metrics = patient_metrics(reference["patient_y"], ensemble_prob)
    log_metrics("three-seed ConvNeXt-B ensemble", ensemble_metrics)
    np.savez_compressed(
        run_dir / "test_predictions_three_seed_ensemble.npz",
        patient_ids=reference["patient_ids"],
        patient_y=reference["patient_y"],
        patient_prob=ensemble_prob,
    )
    final_report = {
        "individual_seed_mean_std": summarize_seed_metrics(metrics_by_seed),
        "individual_seed_metrics": {
            str(seed): json_ready(metrics) for seed, metrics in metrics_by_seed.items()
        },
        "three_seed_ensemble_metrics": json_ready(ensemble_metrics),
        "three_seed_ensemble_bootstrap_95_ci": bootstrap_ci(
            reference["patient_y"], ensemble_prob, args.bootstrap_repeats
        ),
        "external_validation_locked": True,
        "external_validation_evaluated": False,
    }
    with (run_dir / "final_report.json").open("w") as handle:
        json.dump(final_report, handle, indent=2)
    print(f"Final report: {run_dir / 'final_report.json'}", flush=True)


if __name__ == "__main__":
    main()
