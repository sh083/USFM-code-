#!/usr/bin/env python3
"""Auditable de-identified fetal echocardiography training.

Profiles:
  v12_repro: reproduce the historical ConvNeXt-B+CBAM recipe on de-identified
             data, from ImageNet initialization and with frame-level selection.
  paper_v17: patient-balanced, letterboxed ConvNeXt-B training with patient-level
             model selection and optional hierarchical or MIL heads.

No old V8/V12 checkpoint is accepted. The test split is locked unless the user
explicitly passes --evaluate_test after the development protocol is frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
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
    parser.add_argument("--profile", choices=("v12_repro", "paper_v17"), default="paper_v17")
    parser.add_argument(
        "--data_dir",
        default=(
            "/home/guozhong/mydirectory/USFM-master/datasets/"
            "heart_split_2_deidentified_top_only_all_frames_v1"
        ),
    )
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--mode", choices=("frame", "mil"), default=None)
    parser.add_argument("--img_size", type=int, choices=(448, 512), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--encoder_lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--focal_gamma", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--class_weights", type=float, nargs=3, default=None,
                        metavar=("NORMAL", "SIMPLE", "COMPLEX"))
    parser.add_argument("--frames_per_patient_epoch", type=int, default=None)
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
    parser.add_argument("--eval_only", action="store_true",
                        help="Load selected checkpoints without further training.")
    parser.add_argument("--evaluate_test", action="store_true",
                        help="Unlock the internal test only after the protocol is frozen.")
    parser.add_argument("--debug_max_train_batches", type=int, default=0)
    parser.add_argument("--debug_max_eval_batches", type=int, default=0)
    parser.add_argument("--wandb_mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--wandb_project", default="fetal-echo-3class")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_group", default=None)
    parser.add_argument("--wandb_tags", nargs="*", default=[])
    parser.add_argument("--wandb_notes", default=None)
    parser.add_argument("--wandb_watch", action="store_true")
    args = parser.parse_args()

    profile_defaults = {
        "v12_repro": {
            "mode": "frame", "img_size": 448, "seeds": [42], "epochs": 150,
            # The historical batch was 6. On an 11.76 GiB RTX 3080 Ti the
            # no-AMP V12 model needs batch 3; accumulation preserves an
            # effective batch of 6 without changing the architecture.
            "patience": 30, "batch_size": 3, "grad_accum": 2,
            "encoder_lr": 2e-7, "head_lr": 2e-5, "weight_decay": 0.03,
            "warmup_epochs": 5, "focal_gamma": 2.0, "label_smoothing": 0.1,
            "class_weights": [1.0, 1.5, 2.0], "frames_per_patient_epoch": 0,
        },
        "paper_v17": {
            "mode": "frame", "img_size": 448, "seeds": [42, 123, 2026],
            "epochs": 100, "patience": 18, "batch_size": 2, "grad_accum": 4,
            "encoder_lr": 2e-5, "head_lr": 2e-4, "weight_decay": 1e-4,
            "warmup_epochs": 5, "focal_gamma": 1.5, "label_smoothing": 0.05,
            "class_weights": [1.0, 1.1, 1.0], "frames_per_patient_epoch": 8,
        },
    }
    for name, value in profile_defaults[args.profile].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.profile == "v12_repro" and args.mode != "frame":
        parser.error("v12_repro supports frame mode only")
    if not 8 <= args.frames_per_patient <= 16:
        parser.error("--frames_per_patient must be between 8 and 16")
    if args.mil_frame_chunk < 1:
        parser.error("--mil_frame_chunk must be positive")
    if args.mode == "mil" and not args.frame_checkpoint and not args.eval_only:
        parser.error("MIL requires --frame_checkpoint from a stable V17 frame run")
    if args.mode == "mil" and args.profile != "paper_v17":
        parser.error("MIL is available only in paper_v17")
    if args.eval_only and not args.run_dir:
        parser.error("--eval_only requires an existing --run_dir")
    if args.eval_only and args.resume:
        parser.error("Use either --eval_only or --resume, not both")
    return args


def load_wandb(args):
    if args.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError(
            "W&B was requested but is not installed in the active environment."
        ) from error
    return wandb


def init_wandb_seed(args, run_dir: Path, seed: int, records_by_split: dict, job_type: str):
    wandb = load_wandb(args)
    if wandb is None:
        return None
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    id_filename = "wandb_test_run_id.txt" if "test" in job_type else "wandb_run_id.txt"
    id_path = seed_dir / id_filename
    if id_path.exists():
        run_id = id_path.read_text(encoding="utf-8").strip()
    else:
        run_id = wandb.util.generate_id()
        id_path.write_text(run_id + "\n", encoding="utf-8")
    config = json_ready({
        **vars(args),
        "seed": seed,
        "model": "ConvNeXt-Base",
        "num_classes": 3,
        "class_names": list(CLASS_NAMES),
        "external_validation_locked": True,
        "test_used_during_training": False,
        "split_frame_counts": {
            split: len(records) for split, records in records_by_split.items()
        },
        "split_patient_counts": {
            split: len({record.patient_id for record in records})
            for split, records in records_by_split.items()
        },
    })
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=run_id,
        resume="allow" if args.wandb_mode == "online" else None,
        name=f"{args.profile}-{args.mode}-{args.img_size}-seed{seed}-{job_type}",
        group=args.wandb_group or run_dir.name,
        job_type=job_type,
        tags=["fetal-echo", "convnext-base", args.profile, args.mode, *args.wandb_tags],
        notes=args.wandb_notes,
        config=config,
        mode=args.wandb_mode,
        dir=str(seed_dir),
        save_code=True,
        reinit="finish_previous",
    )
    # Explicitly upload this exact source file so the run is self-contained.
    try:
        run.save(str(Path(__file__).resolve()), policy="now")
    except TypeError:
        run.save(str(Path(__file__).resolve()))
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    return run


def init_wandb_aggregate(args, run_dir: Path, records_by_split: dict, job_type: str):
    wandb = load_wandb(args)
    if wandb is None:
        return None
    id_path = run_dir / "wandb_aggregate_run_id.txt"
    if id_path.exists():
        run_id = id_path.read_text(encoding="utf-8").strip()
    else:
        run_id = wandb.util.generate_id()
        id_path.write_text(run_id + "\n", encoding="utf-8")
    config = json_ready({
        **vars(args),
        "seed": -1,
        "model": "ConvNeXt-Base",
        "num_classes": 3,
        "class_names": list(CLASS_NAMES),
        "aggregate_seeds": list(args.seeds),
        "external_validation_locked": True,
        "test_used_during_training": False,
        "split_frame_counts": {
            split: len(records) for split, records in records_by_split.items()
        },
        "split_patient_counts": {
            split: len({record.patient_id for record in records})
            for split, records in records_by_split.items()
        },
    })
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=run_id,
        resume="allow" if args.wandb_mode == "online" else None,
        name=f"{args.profile}-{args.mode}-{args.img_size}-aggregate",
        group=args.wandb_group or run_dir.name,
        job_type=job_type,
        tags=["fetal-echo", "convnext-base", args.profile, "aggregate", *args.wandb_tags],
        notes=args.wandb_notes,
        config=config,
        mode=args.wandb_mode,
        dir=str(run_dir),
        save_code=True,
        reinit="finish_previous",
    )
    try:
        run.save(str(Path(__file__).resolve()), policy="now")
    except TypeError:
        run.save(str(Path(__file__).resolve()))
    return run


def wandb_epoch_payload(row: dict) -> dict:
    return {
        "epoch": row["epoch"],
        "train/loss": row["train_loss"],
        "train/accuracy": row["train_accuracy"],
        "val/patient_selection_score": row["val_patient_score"],
        "val/patient_macro_f1": row["val_patient_macro_f1"],
        "val/patient_macro_auc": row["val_patient_macro_auc"],
        "val/patient_accuracy": row["val_patient_accuracy"],
        "val/recall_normal": row["val_normal_recall"],
        "val/recall_simple": row["val_simple_recall"],
        "val/recall_complex": row["val_complex_recall"],
        "val/frame_macro_f1": row["val_frame_macro_f1"],
        "val/frame_macro_auc": row["val_frame_macro_auc"],
        "system/epoch_seconds": row["seconds"],
    }


def wandb_best_payload(prefix: str, metrics: dict) -> dict:
    payload = {
        f"{prefix}/accuracy": metrics["accuracy"],
        f"{prefix}/macro_f1": metrics["macro_f1"],
        f"{prefix}/macro_auc": metrics["macro_auc"],
        f"{prefix}/minimum_class_recall": metrics["min_recall"],
        f"{prefix}/selection_score": metrics["selection_score"],
    }
    for index, class_name in enumerate(CLASS_NAMES):
        key = class_name.lower()
        payload[f"{prefix}/recall_{key}"] = metrics["recall"][index]
        payload[f"{prefix}/precision_{key}"] = metrics["precision"][index]
        payload[f"{prefix}/f1_{key}"] = metrics["f1_per_class"][index]
        payload[f"{prefix}/auc_{key}"] = metrics["auc_per_class"][index]
    return payload


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def build_transform(img_size: int, train: bool, profile: str):
    if profile == "v12_repro":
        if train:
            return transforms.Compose(
                [
                    transforms.Resize((img_size + 32, img_size + 32)),
                    transforms.RandomCrop(img_size),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.15),
                    transforms.RandomRotation(degrees=15),
                    transforms.RandomAffine(
                        degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)
                    ),
                    transforms.ColorJitter(
                        brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05
                    ),
                    transforms.RandomGrayscale(p=0.05),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                    transforms.RandomErasing(
                        p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)
                    ),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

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


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels = features.shape[:2]
        average = F.adaptive_avg_pool2d(features, 1).view(batch, channels)
        maximum = F.adaptive_max_pool2d(features, 1).view(batch, channels)
        weights = torch.sigmoid(self.shared_mlp(average) + self.shared_mlp(maximum))
        return features * weights.view(batch, channels, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )
        self.norm = nn.BatchNorm2d(1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        average = torch.mean(features, dim=1, keepdim=True)
        maximum = torch.max(features, dim=1, keepdim=True).values
        weights = torch.sigmoid(self.norm(self.conv(torch.cat([average, maximum], dim=1))))
        return features * weights


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.spatial_attention(self.channel_attention(features))


class V12ConvNeXtCBAM(nn.Module):
    """Historical V12 ConvNeXt-B+CBAM architecture, without checkpoint reuse."""

    def __init__(self):
        super().__init__()
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.backbone.classifier = nn.Identity()
        self.cbam3 = CBAM(512)
        self.cbam4 = CBAM(1024)
        self.projection_head = nn.Sequential(
            nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Linear(512, 128)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 3),
        )

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        stages = self.backbone.features
        features = stages[0](images)
        features = stages[1](features)
        features = stages[2](features)
        features = stages[3](features)
        features = stages[4](features)
        features = stages[5](features)
        features = self.cbam3(features)
        features = stages[6](features)
        features = stages[7](features)
        features = self.cbam4(features)
        return self.backbone.avgpool(features).flatten(1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.forward_features(images)
        return {
            "logits": self.classifier(features),
            "projection": self.projection_head(features),
        }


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


class V12FocalLoss(nn.Module):
    """Exact label-smoothed focal formulation used by the historical V12 code."""

    def __init__(self, alpha: torch.Tensor, gamma: float, smoothing: float):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        classes = logits.size(1)
        with torch.no_grad():
            smooth = torch.full_like(logits, self.smoothing / (classes - 1))
            smooth.scatter_(1, targets[:, None], 1.0 - self.smoothing)
        log_probability = F.log_softmax(logits, dim=1)
        focal_weight = (1.0 - log_probability.exp()).pow(self.gamma)
        loss = -(focal_weight * smooth * log_probability).sum(dim=1)
        return (self.alpha[targets] * loss).mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.size(0) <= 1:
            return features.new_zeros(())
        features = F.normalize(features, dim=1)
        similarity = features @ features.T / self.temperature
        same_class = (labels[:, None] == labels[None, :]).float()
        non_diagonal = 1.0 - torch.eye(features.size(0), device=features.device)
        same_class = same_class * non_diagonal
        logits = similarity - similarity.max(dim=1, keepdim=True).values.detach()
        log_probability = logits - torch.log(
            (torch.exp(logits) * non_diagonal).sum(1, keepdim=True) + 1e-8
        )
        mean_log_probability = (same_class * log_probability).sum(1) / torch.clamp(
            same_class.sum(1), min=1.0
        )
        return -mean_log_probability.mean()


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self) -> None:
        for name, parameter in self.model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(parameter, alpha=1.0 - self.decay)

    def apply(self) -> None:
        self.backup = {}
        for name, parameter in self.model.named_parameters():
            if name in self.shadow:
                self.backup[name] = parameter.detach().clone()
                parameter.data.copy_(self.shadow[name])

    def restore(self) -> None:
        for name, parameter in self.model.named_parameters():
            if name in self.backup:
                parameter.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = {name: value.clone() for name, value in state.items()}


def mixup(images: torch.Tensor, targets: torch.Tensor, alpha: float = 0.3):
    weight = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    order = torch.randperm(images.size(0), device=images.device)
    return weight * images + (1.0 - weight) * images[order], targets, targets[order], weight


def cutmix(images: torch.Tensor, targets: torch.Tensor, alpha: float = 1.0):
    weight = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    order = torch.randperm(images.size(0), device=images.device)
    _, _, height, width = images.shape
    ratio = math.sqrt(1.0 - weight)
    crop_height, crop_width = int(height * ratio), int(width * ratio)
    center_y, center_x = np.random.randint(height), np.random.randint(width)
    top = int(np.clip(center_y - crop_height // 2, 0, height))
    bottom = int(np.clip(center_y + crop_height // 2, 0, height))
    left = int(np.clip(center_x - crop_width // 2, 0, width))
    right = int(np.clip(center_x + crop_width // 2, 0, width))
    mixed = images.clone()
    mixed[:, :, top:bottom, left:right] = images[order, :, top:bottom, left:right]
    weight = 1.0 - (bottom - top) * (right - left) / (height * width)
    return mixed, targets, targets[order], weight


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
def evaluate_frame_model(
    model, loader, device, tta_hflip: bool = False, max_batches: int = 0
):
    model.eval()
    labels: list[int] = []
    patient_ids: list[str] = []
    paths: list[str] = []
    probabilities: list[np.ndarray] = []
    for batch_index, (images, targets, batch_patient_ids, batch_paths) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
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
def evaluate_mil_model(model, loader, device, max_batches: int = 0):
    model.eval()
    labels, patient_ids, probabilities = [], [], []
    for batch_index, (images, targets, batch_patient_ids) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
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
    ema: ExponentialMovingAverage | None = None,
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
    supcon = SupConLoss(temperature=0.07) if args.profile == "v12_repro" else None
    for step, batch in enumerate(loader):
        if args.debug_max_train_batches and step >= args.debug_max_train_batches:
            break
        images, targets = batch[0].to(device, non_blocking=True), batch[1].to(device)
        mixed_targets = None
        use_amp = device.type == "cuda" and args.profile != "v12_repro"
        with torch.autocast(device_type="cuda", enabled=use_amp):
            model_images = images
            if args.profile == "v12_repro":
                draw = random.random()
                if draw < 0.2:
                    model_images, first, second, weight = mixup(images, targets, alpha=0.3)
                    mixed_targets = (first, second, weight)
                elif draw < 0.3:
                    model_images, first, second, weight = cutmix(images, targets, alpha=1.0)
                    mixed_targets = (first, second, weight)
            output = model(model_images)
            if mixed_targets is None:
                loss = compute_loss(
                    output, targets, criterion, args.hierarchical,
                    args.hierarchical_weight,
                )
                if supcon is not None:
                    loss = loss + 0.15 * supcon(output["projection"], targets)
            else:
                first, second, weight = mixed_targets
                loss = weight * criterion(output["logits"], first)
                loss = loss + (1.0 - weight) * criterion(output["logits"], second)
            scaled_loss = loss / args.grad_accum
        scaler.scale(scaled_loss).backward()
        debug_last = (
            args.debug_max_train_batches
            and step + 1 >= args.debug_max_train_batches
        )
        if (step + 1) % args.grad_accum == 0 or step + 1 == len(loader) or debug_last:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update()
        total_loss += float(loss.detach()) * targets.size(0)
        if mixed_targets is not None:
            with torch.no_grad(), torch.autocast(
                device_type="cuda", enabled=use_amp
            ):
                train_logits = model(images)["logits"]
        else:
            train_logits = output["logits"]
        correct += int((train_logits.argmax(1) == targets).sum())
        total += targets.size(0)
    if total == 0:
        raise RuntimeError("Training loader produced no usable batches")
    return total_loss / total, correct / total


def build_optimizer(model, args):
    if args.profile == "v12_repro":
        stages = model.backbone.features
        early_parameters = [
            parameter
            for stage in stages[:4]
            for parameter in stage.parameters()
        ]
        middle_parameters = [
            parameter
            for stage in stages[4:]
            for parameter in stage.parameters()
        ]
        head_parameters = list(model.cbam3.parameters())
        head_parameters += list(model.cbam4.parameters())
        head_parameters += list(model.projection_head.parameters())
        head_parameters += list(model.classifier.parameters())
        return torch.optim.AdamW(
            [
                {"params": early_parameters, "lr": args.head_lr * 0.01},
                {"params": middle_parameters, "lr": args.head_lr * 0.1},
                {"params": head_parameters, "lr": args.head_lr},
            ],
            weight_decay=args.weight_decay,
        )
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
    if args.profile == "v12_repro":
        return HistoricalWarmupCosine(
            optimizer, args.warmup_epochs, args.epochs, min_lr=1e-7
        )

    def multiplier(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / max(1, args.warmup_epochs)
        progress = (epoch - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


class HistoricalWarmupCosine:
    """Scheduler state and update order used by the V12 training script."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.current_epoch = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self) -> None:
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            scale = self.current_epoch / self.warmup_epochs
            for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                group["lr"] = base_lr * scale
            return
        progress = (self.current_epoch - self.warmup_epochs) / max(
            1, self.total_epochs - self.warmup_epochs
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = self.min_lr + (base_lr - self.min_lr) * cosine

    def state_dict(self) -> dict:
        return {
            "warmup_epochs": self.warmup_epochs,
            "total_epochs": self.total_epochs,
            "min_lr": self.min_lr,
            "current_epoch": self.current_epoch,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state: dict) -> None:
        self.warmup_epochs = state["warmup_epochs"]
        self.total_epochs = state["total_epochs"]
        self.min_lr = state["min_lr"]
        self.current_epoch = state["current_epoch"]
        self.base_lrs = state["base_lrs"]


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
    train_transform = build_transform(args.img_size, train=True, profile=args.profile)
    eval_transform = build_transform(args.img_size, train=False, profile=args.profile)
    common = {
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
        "worker_init_fn": seed_worker,
        "generator": torch.Generator().manual_seed(seed),
    }
    if args.mode == "frame":
        train_dataset = FrameDataset(records_by_split["train"], train_transform)
        if args.profile == "v12_repro":
            train_loader = DataLoader(
                train_dataset, batch_size=args.batch_size, shuffle=True,
                drop_last=True, **common,
            )
        else:
            train_sampler = PatientBalancedSampler(
                records_by_split["train"], args.frames_per_patient_epoch, seed
            )
            train_loader = DataLoader(
                train_dataset, batch_size=args.batch_size, sampler=train_sampler,
                drop_last=True, **common,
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
    if args.profile == "v12_repro":
        return V12ConvNeXtCBAM()
    if args.mode == "frame":
        return FrameClassifier()
    model = AttentionMILClassifier(
        train_encoder=args.train_encoder_in_mil,
        frame_chunk=args.mil_frame_chunk,
    )
    if not args.eval_only:
        load_frame_encoder(model, args.frame_checkpoint)
    if not args.train_encoder_in_mil:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    return model


def evaluate_for_mode(model, loader, device, args, final: bool = False):
    if args.mode == "frame":
        return evaluate_frame_model(
            model, loader, device, tta_hflip=final and args.tta_hflip,
            max_batches=args.debug_max_eval_batches,
        )
    return evaluate_mil_model(
        model, loader, device, max_batches=args.debug_max_eval_batches
    )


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
    best_patient_path = seed_dir / "best_patient_score.pth"
    best_frame_path = seed_dir / "best_frame_f1.pth"
    best_path = best_frame_path if args.profile == "v12_repro" else best_patient_path
    last_path = seed_dir / "last.pth"
    history_path = seed_dir / "history.csv"
    wandb_run = init_wandb_seed(
        args, run_dir, seed, records_by_split,
        job_type="train" if not args.resume else "resume",
    )
    train_loader, val_loader, test_loader = build_loaders(records_by_split, args, seed)
    model = make_model(args).to(device)
    if wandb_run is not None and args.wandb_watch:
        wandb_run.watch(model, log="gradients", log_freq=100)
    class_weights = torch.tensor(args.class_weights, device=device)
    if args.profile == "v12_repro":
        criterion = V12FocalLoss(
            class_weights, args.focal_gamma, args.label_smoothing
        )
    else:
        criterion = FocalCrossEntropy(
            class_weights, args.focal_gamma, args.label_smoothing
        )
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and args.profile != "v12_repro"
    )
    ema = ExponentialMovingAverage(model, decay=0.999) if args.profile == "v12_repro" else None
    start_epoch, best_score, patience_count = 0, -1.0, 0
    best_patient_score, best_frame_f1 = -1.0, -1.0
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
        best_patient_score = checkpoint.get("best_patient_score", -1.0)
        best_frame_f1 = checkpoint.get("best_frame_f1", -1.0)
        if ema is not None and "ema_state_dict" in checkpoint:
            ema.load_state_dict(checkpoint["ema_state_dict"])
        history = checkpoint.get("history", [])
        print(f"Seed {seed}: resumed at epoch {start_epoch}", flush=True)

    already_stopped = args.resume and patience_count >= args.patience
    if already_stopped:
        print(
            f"Seed {seed}: checkpoint already met early-stopping criterion; "
            "training is not extended.",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs) if not already_stopped else ():
        started = time.time()
        train_loss, train_accuracy = train_epoch(
            model, train_loader, optimizer, scaler, criterion, device, args, epoch, ema
        )
        if ema is not None:
            ema.apply()
        validation = evaluate_for_mode(model, val_loader, device, args, final=False)
        if ema is not None:
            ema.restore()
        metrics = validation["patient_metrics"]
        frame_metrics = validation.get("frame_metrics", metrics)
        primary_score = (
            frame_metrics["macro_f1"]
            if args.profile == "v12_repro"
            else metrics["selection_score"]
        )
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
            "val_frame_macro_f1": frame_metrics["macro_f1"],
            "val_frame_macro_auc": frame_metrics["macro_auc"],
            "seconds": time.time() - started,
        }
        history.append(row)
        log_metrics(f"seed={seed} epoch={epoch + 1}", metrics)
        if wandb_run is not None:
            wandb_run.log(wandb_epoch_payload(row), step=epoch + 1)
        checkpoint_payload = {
            "epoch": epoch + 1,
            "best_score": primary_score,
            "val_patient_metrics": json_ready(metrics),
            "val_frame_metrics": json_ready(frame_metrics),
            "seed": seed,
            "args": vars(args),
            "profile": args.profile,
            "checkpoint_selection": (
                "validation_frame_macro_f1" if args.profile == "v12_repro"
                else "0.7*patient_macro_f1+0.3*minimum_class_recall"
            ),
        }
        if metrics["selection_score"] > best_patient_score:
            best_patient_score = metrics["selection_score"]
            if ema is not None:
                ema.apply()
            checkpoint_payload["model_state_dict"] = model.state_dict()
            torch.save(checkpoint_payload, best_patient_path)
            if ema is not None:
                ema.restore()
        if frame_metrics["macro_f1"] > best_frame_f1:
            best_frame_f1 = frame_metrics["macro_f1"]
            if ema is not None:
                ema.apply()
            checkpoint_payload["model_state_dict"] = model.state_dict()
            torch.save(checkpoint_payload, best_frame_path)
            if ema is not None:
                ema.restore()
        if primary_score > best_score:
            best_score = primary_score
            patience_count = 0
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
                "best_patient_score": best_patient_score,
                "best_frame_f1": best_frame_f1,
                "patience_count": patience_count,
                "history": history,
                "seed": seed,
                "args": vars(args),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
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
    del model, optimizer, scheduler, scaler, train_loader, val_loader, ema
    if wandb_run is not None:
        wandb_run.summary["best_epoch"] = int(torch.load(
            best_path, map_location="cpu", weights_only=False
        )["epoch"])
        wandb_run.summary["best_primary_score"] = float(best_score)
        wandb_run.summary["best_patient_selection_score"] = float(best_patient_score)
        wandb_run.summary["best_frame_macro_f1"] = float(best_frame_f1)
        if history:
            wandb_run.log(wandb_epoch_payload(history[-1]), step=history[-1]["epoch"])
        wandb_run.finish()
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
        geometry = "square" if args.profile == "v12_repro" else "letterbox"
        args.run_dir = (
            f"checkpoints/heart_3class_{args.profile}_deid_{args.mode}_"
            f"{geometry}{args.img_size}_{timestamp}"
        )
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        training_config_path = run_dir / "config.json"
        if not training_config_path.is_file():
            raise FileNotFoundError(f"Training config not found: {training_config_path}")
        with training_config_path.open() as handle:
            training_config = json.load(handle)
        if training_config.get("profile") != args.profile:
            raise RuntimeError(
                f"Profile mismatch: checkpoint run used {training_config.get('profile')}, "
                f"command requested {args.profile}"
            )
        for name in (
            "data_dir", "mode", "img_size", "batch_size", "encoder_lr", "head_lr",
            "weight_decay", "focal_gamma", "label_smoothing", "class_weights",
            "frames_per_patient_epoch", "frames_per_patient", "mil_frame_chunk",
            "hierarchical", "hierarchical_weight", "train_encoder_in_mil",
        ):
            if name in training_config:
                setattr(args, name, training_config[name])
    source_path = Path(__file__).resolve()
    destination = run_dir / "training_source_snapshot.py"
    if source_path != destination and not destination.exists():
        shutil.copy2(source_path, destination)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; run_dir={run_dir}", flush=True)
    print(f"Profile: {args.profile}; test_evaluation={args.evaluate_test}", flush=True)
    print("External validation is LOCKED and is not accepted by this script.", flush=True)

    records_by_split = {
        split: scan_split(Path(args.data_dir), split)
        for split in ("train", "val", "test")
    }
    audit = audit_splits(records_by_split)
    with (run_dir / "data_split_audit.json").open("w") as handle:
        json.dump(json_ready(audit), handle, indent=2)
    config_name = "evaluation_config.json" if args.eval_only else "config.json"
    with (run_dir / config_name).open("w") as handle:
        json.dump(
            {
                **vars(args),
                "external_validation_locked": True,
                "checkpoint_selection": (
                    "validation_frame_macro_f1"
                    if args.profile == "v12_repro"
                    else "0.7*patient_macro_f1+0.3*minimum_class_recall"
                ),
                "test_used_during_training": False,
                "augmentation": {
                    "recipe": args.profile,
                    "vertical_flip": args.profile == "v12_repro",
                    "random_grayscale": args.profile == "v12_repro",
                    "hue_jitter": args.profile == "v12_repro",
                    "brightness": 0.3 if args.profile == "v12_repro" else 0.18,
                    "contrast": 0.3 if args.profile == "v12_repro" else 0.18,
                    "letterbox": args.profile == "paper_v17",
                },
            },
            handle,
            indent=2,
        )

    trained = []
    if args.eval_only:
        checkpoint_name = (
            "best_frame_f1.pth"
            if args.profile == "v12_repro"
            else "best_patient_score.pth"
        )
        for seed in args.seeds:
            best_path = run_dir / f"seed_{seed}" / checkpoint_name
            if not best_path.is_file():
                raise FileNotFoundError(f"Selected checkpoint not found: {best_path}")
            trained.append((seed, best_path))
    else:
        for seed in args.seeds:
            print(f"\n===== TRAIN SEED {seed} =====", flush=True)
            best_path, _ = train_seed(records_by_split, args, seed, run_dir, device)
            trained.append((seed, best_path))

    if not args.evaluate_test:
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
        aggregate_run = init_wandb_aggregate(
            args, run_dir, records_by_split, job_type="development_summary"
        )
        if aggregate_run is not None:
            for seed, best_path in trained:
                checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
                payload = {
                    f"development/seed_{seed}_best_epoch": checkpoint["epoch"],
                    f"development/seed_{seed}_primary_score": checkpoint["best_score"],
                }
                payload.update(
                    wandb_best_payload(
                        f"development_seed_{seed}", checkpoint["val_patient_metrics"]
                    )
                )
                aggregate_run.log(payload)
            aggregate_run.finish()
        print("Development run complete; test split remains locked.", flush=True)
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
        test_run = init_wandb_seed(
            args, run_dir, seed, records_by_split, job_type="locked_test_evaluation"
        )
        if test_run is not None:
            test_run.log(wandb_best_payload("test", result["patient_metrics"]))
            test_run.summary["evaluation_locked"] = True
            test_run.summary["external_validation_evaluated"] = False
            test_run.finish()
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
    log_metrics("mean-probability ConvNeXt-B ensemble", ensemble_metrics)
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
    aggregate_run = init_wandb_aggregate(
        args, run_dir, records_by_split, job_type="locked_test_summary"
    )
    if aggregate_run is not None:
        aggregate_run.log(wandb_best_payload("test/ensemble", ensemble_metrics))
        aggregate_run.summary["test/ensemble_macro_f1"] = ensemble_metrics["macro_f1"]
        aggregate_run.summary["test/ensemble_macro_auc"] = ensemble_metrics["macro_auc"]
        aggregate_run.summary["test/ensemble_accuracy"] = ensemble_metrics["accuracy"]
        aggregate_run.finish()
    print(f"Final report: {run_dir / 'final_report.json'}", flush=True)


if __name__ == "__main__":
    main()
