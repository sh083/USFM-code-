#!/usr/bin/env python3
"""V18.3.3: controlled cross-entropy versus focal full-frame MIL experiment.

Every patient bag contains ALL frames during training and evaluation.
Use --pooling mean or attention with the SAME completed frame checkpoint.
The encoder is frozen; cached features use deterministic letterbox transforms.
The paper_v18_2 defaults disable auxiliary loss and use smoothed cross entropy.
Override --loss_type focal for the matched control. Both use head LR 3e-5.
No claim of improved performance is made before held-out evaluation.

Auditable de-identified fetal echocardiography training.

Profiles:
  v12_repro: reproduce the historical ConvNeXt-B+CBAM recipe on de-identified
             data, from ImageNet initialization and with frame-level selection.
  paper_v17: patient-balanced, letterboxed ConvNeXt-B training with patient-level
             model selection and optional hierarchical or MIL heads.
  paper_v18: original publication candidate with interleaved patient sampling,
             ConvNeXt-B+CBAM, hierarchical-consistent prediction, EMA, and
             gated-attention MIL initialized from the frame model.
  paper_v18_1: severity-focused update with validation-only fusion selection,
               hierarchy consistency, exam-spanning MIL sampling, and delayed
               partial encoder unfreezing.

No old V8/V12 checkpoint is accepted. The test split is locked unless the user
explicitly passes both --evaluate_test and --final_test_once after the complete
development protocol is frozen. A run directory cannot evaluate the test twice.
"""

from __future__ import annotations

import tempfile
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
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
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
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
SCRIPT_VERSION = "18.3.3"
ALL_FRAMES_DATA_DIR = (
    "/home/guozhong/mydirectory/USFM-master/datasets/"
    "heart_split_2_deidentified_top_only_all_frames_v1"
)
REFINED_DATA_DIR = (
    "/home/guozhong/mydirectory/USFM-master/datasets/"
    "heart_split_2_deidentified_top_only_2d_color_refined_v2"
)


@dataclass(frozen=True)
class FrameRecord:
    path: str
    label: int
    patient_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("v12_repro", "paper_v17", "paper_v18", "paper_v18_1", "paper_v18_2"),
        default="paper_v18_2",
    )
    parser.add_argument(
        "--data_dir",
        default=None,
    )
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--mode", choices=("frame", "mil"), default=None)
    parser.add_argument("--architecture", choices=("plain", "cbam"), default=None)
    parser.add_argument("--img_size", type=int, choices=(448, 512), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--encoder_lr", type=float, default=None)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--focal_gamma", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--loss_type", choices=("cross_entropy", "focal"), default=None)
    parser.add_argument("--class_weights", type=float, nargs=3, default=None,
                        metavar=("NORMAL", "SIMPLE", "COMPLEX"))
    parser.add_argument(
        "--complexity_class_weights", type=float, nargs=2, default=None,
        metavar=("SIMPLE", "COMPLEX"),
        help="Cost weights for the auxiliary Simple-versus-Complex head.",
    )
    parser.add_argument("--frames_per_patient_epoch", type=int, default=None)
    parser.add_argument("--frames_per_patient", type=int, default=12)
    parser.add_argument("--mil_frame_chunk", type=int, default=2)
    parser.add_argument(
        "--mil_sampling", choices=("random", "uniform_jitter"), default=None,
        help="Training-frame sampling within each patient examination.",
    )
    parser.add_argument("--mil_unfreeze_epoch", type=int, default=None)
    parser.add_argument("--mil_encoder_lr", type=float, default=None)
    parser.add_argument("--mil_unfreeze_stages", type=int, default=None)
    hierarchy = parser.add_mutually_exclusive_group()
    hierarchy.add_argument("--hierarchical", dest="hierarchical", action="store_true")
    hierarchy.add_argument("--no_hierarchical", dest="hierarchical", action="store_false")
    parser.set_defaults(hierarchical=None)
    parser.add_argument("--hierarchical_weight", type=float, default=None)
    parser.add_argument("--hierarchical_fusion_weight", type=float, default=None)
    parser.add_argument("--hierarchical_consistency_weight", type=float, default=None)
    parser.add_argument(
        "--validation_fusion_weights", type=float, nargs="+", default=None,
        help="Prespecified direct/hierarchical fusion candidates for validation only.",
    )
    parser.add_argument(
        "--select_fusion_on_validation",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--ema_decay", type=float, default=None)
    parser.add_argument("--frame_checkpoint", default=None)
    parser.add_argument(
        "--train_encoder_in_mil",
        action="store_true",
        help="MIL defaults to a frozen frame encoder to fit 12 GB GPUs.",
    )
    parser.add_argument("--tta_hflip", action="store_true")
    parser.add_argument("--hflip_probability", type=float, default=None)
    parser.add_argument(
        "--eval_all_mil_frames",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use every available frame per patient for MIL validation/test.",
    )
    parser.add_argument(
        "--audit_exact_duplicates",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--audit_only",
        action="store_true",
        help="Write split/provenance audits and exit without loading a model.",
    )
    parser.add_argument("--bootstrap_repeats", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval_only", action="store_true",
                        help="Load selected checkpoints without further training.")
    parser.add_argument(
        "--validation_sweep_checkpoint",
        default=None,
        help=(
            "Evaluate one existing frame checkpoint on validation and select only "
            "among --validation_fusion_weights; never opens test."
        ),
    )
    parser.add_argument("--evaluate_test", action="store_true",
                        help="Unlock the internal test only after the protocol is frozen.")
    parser.add_argument(
        "--final_test_once",
        action="store_true",
        help="Required acknowledgement for the one-time locked internal test.",
    )
    parser.add_argument("--debug_max_train_batches", type=int, default=0)
    parser.add_argument("--debug_max_eval_batches", type=int, default=0)
    parser.add_argument("--wandb_mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--wandb_project", default="fetal-echo-3class")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_group", default=None)
    parser.add_argument("--wandb_tags", nargs="*", default=[])
    parser.add_argument("--wandb_notes", default=None)
    parser.add_argument("--wandb_watch", action="store_true")
    parser.add_argument(
        "--wandb_log_artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upload small, non-sensitive result files to W&B as an artifact.",
    )
    parser.add_argument(
        "--wandb_log_model",
        action="store_true",
        help="Also upload selected checkpoint files; disabled by default because they are large.",
    )
    parser.add_argument("--feature_cache_dir", default="checkpoints/full_frame_feature_cache")
    parser.add_argument("--feature_batch_size", type=int, default=4)
    parser.add_argument("--pooling", choices=("mean", "attention"), default="attention")
    parser.set_defaults(mode="mil", profile="paper_v18_2", mil_unfreeze_epoch=-1)
    args = parser.parse_args()
    if args.mode != "mil" or args.train_encoder_in_mil or args.mil_unfreeze_epoch != -1:
        parser.error("Cached full-frame MIL requires frozen encoder: mode=mil, mil_unfreeze_epoch=-1")
    if args.feature_batch_size < 1:
        parser.error("feature_batch_size must be positive")
    if not args.frame_checkpoint:
        parser.error("Full-frame features require --frame_checkpoint, including evaluation")
    if args.batch_size not in (None, 1):
        parser.error("Variable-length full-frame bags require batch_size=1")
    if args.profile not in ("paper_v18_1", "paper_v18_2"):
        parser.error("Full-frame cached MIL supports paper_v18_1 or paper_v18_2")
    args.batch_size = 1
    args.eval_batch_size = 1
    user_batch_size = args.batch_size
    user_eval_batch_size = args.eval_batch_size
    user_grad_accum = args.grad_accum

    profile_defaults = {
        "v12_repro": {
            "data_dir": ALL_FRAMES_DATA_DIR,
            "mode": "frame", "architecture": "cbam", "img_size": 448,
            "seeds": [42], "epochs": 150,
            # The historical batch was 6. On an 11.76 GiB RTX 3080 Ti the
            # no-AMP V12 model needs batch 3; accumulation preserves an
            # effective batch of 6 without changing the architecture.
            "patience": 30, "batch_size": 3, "eval_batch_size": 3,
            "grad_accum": 2,
            "encoder_lr": 2e-7, "head_lr": 2e-5, "weight_decay": 0.03,
            "warmup_epochs": 5, "focal_gamma": 2.0, "label_smoothing": 0.1,
            "loss_type": "focal", "class_weights": [1.0, 1.5, 2.0],
            "complexity_class_weights": [1.0, 1.0],
            "frames_per_patient_epoch": 0, "hierarchical": False,
            "hierarchical_weight": 0.0, "hierarchical_fusion_weight": 0.0,
            "hierarchical_consistency_weight": 0.0,
            "validation_fusion_weights": [0.0],
            "select_fusion_on_validation": False,
            "ema_decay": 0.999, "hflip_probability": 0.5,
            "eval_all_mil_frames": False, "mil_sampling": "random",
            "mil_unfreeze_epoch": -1, "mil_encoder_lr": 1e-6,
            "mil_unfreeze_stages": 2, "audit_exact_duplicates": False,
        },
        "paper_v17": {
            "data_dir": ALL_FRAMES_DATA_DIR,
            "mode": "frame", "architecture": "plain", "img_size": 448,
            "seeds": [42, 123, 2026], "epochs": 100, "patience": 18,
            "batch_size": 2, "eval_batch_size": 2, "grad_accum": 4,
            "encoder_lr": 2e-5, "head_lr": 2e-4, "weight_decay": 1e-4,
            "warmup_epochs": 5, "focal_gamma": 1.5, "label_smoothing": 0.05,
            "loss_type": "focal", "class_weights": [1.0, 1.1, 1.0],
            "complexity_class_weights": [1.0, 1.0],
            "frames_per_patient_epoch": 8, "hierarchical": False,
            "hierarchical_weight": 0.25, "hierarchical_fusion_weight": 0.0,
            "hierarchical_consistency_weight": 0.0,
            "validation_fusion_weights": [0.0],
            "select_fusion_on_validation": False,
            "ema_decay": 0.0, "hflip_probability": 0.5,
            "eval_all_mil_frames": False, "mil_sampling": "random",
            "mil_unfreeze_epoch": -1, "mil_encoder_lr": 1e-6,
            "mil_unfreeze_stages": 2, "audit_exact_duplicates": False,
        },
        "paper_v18": {
            "data_dir": ALL_FRAMES_DATA_DIR,
            "mode": "frame", "architecture": "cbam", "img_size": 448,
            "seeds": [42, 123, 2026], "epochs": 120, "patience": 22,
            "batch_size": 2, "eval_batch_size": 4, "grad_accum": 4,
            "encoder_lr": 1e-5, "head_lr": 1e-4, "weight_decay": 1e-4,
            "warmup_epochs": 5, "focal_gamma": 1.0, "label_smoothing": 0.05,
            "loss_type": "focal", "class_weights": [1.0, 1.1, 1.0],
            "complexity_class_weights": [1.0, 1.0],
            "frames_per_patient_epoch": 8, "hierarchical": True,
            "hierarchical_weight": 0.20, "hierarchical_fusion_weight": 0.25,
            "hierarchical_consistency_weight": 0.0,
            "validation_fusion_weights": [0.25],
            "select_fusion_on_validation": False,
            "ema_decay": 0.999, "hflip_probability": 0.5,
            "eval_all_mil_frames": True, "mil_sampling": "random",
            "mil_unfreeze_epoch": -1, "mil_encoder_lr": 1e-6,
            "mil_unfreeze_stages": 2, "audit_exact_duplicates": False,
        },
        "paper_v18_1": {
            "data_dir": REFINED_DATA_DIR,
            "mode": "frame", "architecture": "cbam", "img_size": 448,
            "seeds": [42, 123, 2026], "epochs": 100, "patience": 18,
            "batch_size": 2, "eval_batch_size": 4, "grad_accum": 4,
            "encoder_lr": 1e-5, "head_lr": 1e-4, "weight_decay": 1e-4,
            "warmup_epochs": 5, "focal_gamma": 1.0, "label_smoothing": 0.05,
            "loss_type": "focal", "class_weights": [1.0, 1.05, 1.05],
            "complexity_class_weights": [1.0, 1.10],
            "frames_per_patient_epoch": 8, "hierarchical": True,
            "hierarchical_weight": 0.20, "hierarchical_fusion_weight": 0.25,
            "hierarchical_consistency_weight": 0.05,
            "validation_fusion_weights": [0.0, 0.1, 0.25, 0.5],
            "select_fusion_on_validation": True,
            "ema_decay": 0.999, "hflip_probability": 0.0,
            "eval_all_mil_frames": True, "mil_sampling": "uniform_jitter",
            "mil_unfreeze_epoch": 8, "mil_encoder_lr": 1e-6,
            "mil_unfreeze_stages": 2, "audit_exact_duplicates": True,
        },
    }
    # V18.2 keeps the V18.1 hyperparameter recipe while fixing state,
    # sampling, loss-normalization, and checkpoint persistence issues.
    profile_defaults["paper_v18_2"] = dict(profile_defaults["paper_v18_1"])
    profile_defaults["paper_v18_2"].update({
        "loss_type": "cross_entropy", "head_lr": 3e-5,
        "hierarchical_weight": 0.0, "hierarchical_consistency_weight": 0.0,
        "hierarchical_fusion_weight": 0.0, "validation_fusion_weights": [0.0],
    })
    for name, value in profile_defaults[args.profile].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.profile in ("paper_v18_1", "paper_v18_2") and args.mode == "mil":
        # Delayed partial unfreezing retains a graph for each sampled frame.
        # These defaults keep the effective batch at eight on 12 GB GPUs.
        if user_batch_size is None:
            args.batch_size = 1
        if user_eval_batch_size is None:
            args.eval_batch_size = 1
        if user_grad_accum is None:
            args.grad_accum = 8
    if args.profile == "v12_repro" and args.mode != "frame":
        parser.error("v12_repro supports frame mode only")
    if not 8 <= args.frames_per_patient <= 16:
        parser.error("--frames_per_patient must be between 8 and 16")
    if args.mil_frame_chunk < 1:
        parser.error("--mil_frame_chunk must be positive")
    if args.mode == "mil" and not args.frame_checkpoint and not args.eval_only:
        parser.error("MIL requires --frame_checkpoint from a stable V17 frame run")
    if (
        args.mode == "mil"
        and not args.eval_only
        and len(args.seeds) > 1
        and "{seed}" not in args.frame_checkpoint
    ):
        parser.error(
            "Multi-seed MIL requires {seed} in --frame_checkpoint so each MIL "
            "run uses its corresponding frame model"
        )
    if args.mode == "mil" and args.profile not in (
        "paper_v17", "paper_v18", "paper_v18_1", "paper_v18_2"
    ):
        parser.error("MIL is available only in paper_v17/paper_v18/paper_v18_1")
    if args.validation_sweep_checkpoint and args.mode != "frame":
        parser.error("--validation_sweep_checkpoint currently supports frame mode only")
    if (
        args.validation_sweep_checkpoint
        and len(args.seeds) > 1
        and "{seed}" not in args.validation_sweep_checkpoint
    ):
        parser.error("Multi-seed validation sweep requires {seed} in the checkpoint path")
    if args.eval_only and not args.run_dir:
        parser.error("--eval_only requires an existing --run_dir")
    if args.resume and not args.run_dir:
        parser.error("--resume requires an existing --run_dir")
    if args.eval_only and args.resume:
        parser.error("Use either --eval_only or --resume, not both")
    if args.validation_sweep_checkpoint and (
        args.eval_only or args.resume or args.evaluate_test or args.audit_only
    ):
        parser.error(
            "--validation_sweep_checkpoint is a validation-only standalone action"
        )
    if args.audit_only and (args.eval_only or args.resume or args.evaluate_test):
        parser.error("--audit_only cannot be combined with train/evaluation resume flags")
    if args.evaluate_test and not args.final_test_once:
        parser.error("--evaluate_test also requires --final_test_once")
    if not 0.0 <= args.hierarchical_fusion_weight <= 1.0:
        parser.error("--hierarchical_fusion_weight must be in [0, 1]")
    if any(not 0.0 <= weight <= 1.0 for weight in args.validation_fusion_weights):
        parser.error("--validation_fusion_weights values must be in [0, 1]")
    if not args.validation_fusion_weights:
        parser.error("--validation_fusion_weights cannot be empty")
    if args.select_fusion_on_validation and not args.hierarchical:
        parser.error("Validation fusion selection requires --hierarchical")
    if any(weight <= 0.0 for weight in args.complexity_class_weights):
        parser.error("--complexity_class_weights values must be positive")
    if args.hierarchical_consistency_weight < 0.0:
        parser.error("--hierarchical_consistency_weight must be non-negative")
    if args.mil_unfreeze_epoch < -1:
        parser.error("--mil_unfreeze_epoch must be -1 or non-negative")
    if args.mil_encoder_lr <= 0.0:
        parser.error("--mil_encoder_lr must be positive")
    if not 1 <= args.mil_unfreeze_stages <= 8:
        parser.error("--mil_unfreeze_stages must be between 1 and 8")
    if not 0.0 <= args.hflip_probability <= 1.0:
        parser.error("--hflip_probability must be in [0, 1]")
    if not 0.0 <= args.ema_decay < 1.0:
        parser.error("--ema_decay must be in [0, 1)")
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


def log_wandb_result_artifact(
    args,
    run,
    run_dir: Path,
    artifact_name: str,
    files: Iterable[Path],
    description: str,
) -> None:
    """Upload reproducibility reports while excluding images and predictions."""
    if run is None or not args.wandb_log_artifacts:
        return
    wandb = load_wandb(args)
    if wandb is None:
        return
    artifact = wandb.Artifact(
        artifact_name,
        type="results",
        description=description,
        metadata={
            "script_version": SCRIPT_VERSION,
            "profile": args.profile,
            "mode": args.mode,
            "img_size": args.img_size,
            "contains_patient_images": False,
            "contains_prediction_npz": False,
        },
    )
    added = 0
    for file_path in files:
        path = Path(file_path)
        if not path.is_file():
            continue
        try:
            artifact_path = path.relative_to(run_dir)
        except ValueError:
            artifact_path = Path(path.name)
        artifact.add_file(str(path), name=str(artifact_path))
        added += 1
    if added == 0:
        return
    run.log_artifact(artifact, aliases=["latest"])
    print(
        f"W&B result artifact queued: {artifact_name} ({added} files)",
        flush=True,
    )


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
        **{f"diagnostics/{key}": value for key, value in row.items()
           if key.startswith(("train_loss_", "val_loss_", "val_direct_", "val_hierarchical_", "val_probability_"))
           or key in ("head_lr_used", "selection_fusion_weight")},
    }


def wandb_best_payload(prefix: str, metrics: dict) -> dict:
    payload = {
        f"{prefix}/accuracy": metrics["accuracy"],
        f"{prefix}/balanced_accuracy": metrics["balanced_accuracy"],
        f"{prefix}/mcc": metrics["mcc"],
        f"{prefix}/macro_f1": metrics["macro_f1"],
        f"{prefix}/macro_auc": metrics["macro_auc"],
        f"{prefix}/macro_average_precision": metrics["macro_average_precision"],
        f"{prefix}/brier_score": metrics["brier_score"],
        f"{prefix}/ece_15": metrics["ece_15"],
        f"{prefix}/minimum_class_recall": metrics["min_recall"],
        f"{prefix}/selection_score": metrics["selection_score"],
    }
    for index, class_name in enumerate(CLASS_NAMES):
        key = class_name.lower()
        payload[f"{prefix}/recall_{key}"] = metrics["recall"][index]
        payload[f"{prefix}/precision_{key}"] = metrics["precision"][index]
        payload[f"{prefix}/f1_{key}"] = metrics["f1_per_class"][index]
        payload[f"{prefix}/auc_{key}"] = metrics["auc_per_class"][index]
        payload[f"{prefix}/average_precision_{key}"] = metrics[
            "average_precision_per_class"
        ][index]
        payload[f"{prefix}/specificity_{key}"] = metrics["specificity"][index]
    return payload


def atomic_torch_save(payload, destination):
    destination = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(str(destination.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def capture_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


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


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_exact_duplicate_leakage(
    records_by_split: dict[str, list[FrameRecord]],
) -> dict:
    """Fail when identical image bytes occur in different patient splits."""
    by_digest: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    total = sum(map(len, records_by_split.values()))
    done = 0
    print(f"Hash audit: reading {total} images", flush=True)
    for split, records in records_by_split.items():
        for record in records:
            done += 1
            if done % 2000 == 0:
                print(f"Hash audit: {done}/{total}", flush=True)
            by_digest[sha256_file(record.path)].append(
                (split, record.patient_id, record.path)
            )
    cross_split = []
    for digest, occurrences in by_digest.items():
        if len({item[0] for item in occurrences}) > 1:
            cross_split.append({"sha256": digest, "occurrences": occurrences})
    report = {
        "images_hashed": sum(len(records) for records in records_by_split.values()),
        "unique_hashes": len(by_digest),
        "cross_split_duplicate_groups": cross_split,
    }
    return report


def runtime_provenance() -> dict:
    payload = {
        "script_version": SCRIPT_VERSION,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        payload["devices"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    return payload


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


def build_transform(
    img_size: int,
    train: bool,
    profile: str,
    hflip_probability: float = 0.5,
):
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

    if profile in ("paper_v18", "paper_v18_1", "paper_v18_2"):
        operations = []
        if train:
            operations.append(transforms.ColorJitter(brightness=0.15, contrast=0.15))
        operations.append(Letterbox(img_size))
        if train:
            operations.extend(
                [
                    transforms.RandomHorizontalFlip(p=hflip_probability),
                    transforms.RandomAffine(
                        degrees=8,
                        translate=(0.03, 0.03),
                        scale=(0.95, 1.05),
                        interpolation=InterpolationMode.BILINEAR,
                        fill=0,
                    ),
                ]
            )
        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        return transforms.Compose(operations)

    operations = []
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=hflip_probability),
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
    """Give every patient equal exposure and disperse correlated frames."""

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
        # Without this shuffle, each mini-batch contains consecutive frames
        # from one patient. That produces highly correlated, single-class
        # gradients when the GPU-limited batch size is two.
        rng.shuffle(selected)
        return iter(selected)


class PatientDataset(Dataset):
    def __init__(
        self,
        records: list[FrameRecord],
        transform,
        frames_per_patient: int,
        train: bool,
        seed: int,
        sampling: str = "random",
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
        self.sampling = sampling
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.groups)

    def _indices(self, count: int, index: int) -> np.ndarray:
        if self.train:
            rng = np.random.default_rng(self.seed + self.epoch * 100003 + index)
            if self.sampling == "uniform_jitter" and count >= self.frames_per_patient:
                # One frame per temporal/file-order segment improves examination
                # coverage while retaining stochastic sampling across epochs.
                edges = np.linspace(0, count, self.frames_per_patient + 1).astype(int)
                return np.asarray(
                    [rng.integers(edges[i], max(edges[i] + 1, edges[i + 1]))
                     for i in range(self.frames_per_patient)],
                    dtype=np.int64,
                )
            return rng.choice(count, self.frames_per_patient, replace=count < self.frames_per_patient)
        if self.frames_per_patient == 0:
            return np.arange(count)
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
    def __init__(self, pretrained: bool = True, use_cbam: bool = False):
        super().__init__()
        weights = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = convnext_base(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.norm = backbone.classifier[0]
        self.feature_dim = 1024
        self.use_cbam = use_cbam
        self.cbam3 = CBAM(512) if use_cbam else nn.Identity()
        self.cbam4 = CBAM(1024) if use_cbam else nn.Identity()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.use_cbam:
            features = self.features[0](images)
            features = self.features[1](features)
            features = self.features[2](features)
            features = self.features[3](features)
            features = self.features[4](features)
            features = self.features[5](features)
            features = self.cbam3(features)
            features = self.features[6](features)
            features = self.features[7](features)
            features = self.cbam4(features)
        else:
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
    def __init__(self, architecture: str):
        super().__init__()
        self.encoder = ConvNeXtEncoder(
            pretrained=True, use_cbam=architecture == "cbam"
        )
        self.heads = MultiTaskHeads(self.encoder.feature_dim)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.heads(self.encoder(images))


class AttentionMILClassifier(nn.Module):
    def __init__(self, train_encoder: bool, frame_chunk: int, architecture: str):
        super().__init__()
        self.encoder = ConvNeXtEncoder(
            pretrained=False, use_cbam=architecture == "cbam"
        )
        self.train_encoder = train_encoder
        self.frame_chunk = frame_chunk
        self.attention_v = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, 256), nn.Tanh()
        )
        self.attention_u = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, 256), nn.Sigmoid()
        )
        self.attention_w = nn.Linear(256, 1)
        self.pool_projection = nn.Sequential(
            nn.Linear(self.encoder.feature_dim * 2, self.encoder.feature_dim),
            nn.LayerNorm(self.encoder.feature_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.heads = MultiTaskHeads(self.encoder.feature_dim)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size, frames = images.shape[:2]
        flat = images.flatten(0, 1)
        if images.ndim == 3:
            features = flat
        elif self.train_encoder:
            features = torch.cat(
                [self.encoder(chunk) for chunk in flat.split(self.frame_chunk)], dim=0
            )
        else:
            with torch.no_grad():
                features = torch.cat(
                    [self.encoder(chunk) for chunk in flat.split(self.frame_chunk)], dim=0
                )
        features = features.view(batch_size, frames, -1)
        gated = self.attention_v(features) * self.attention_u(features)
        attention = torch.softmax(self.attention_w(gated).squeeze(-1), dim=1)
        if getattr(self, "pooling", "attention") == "mean":
            attention = torch.ones_like(attention) / frames
        weighted = torch.sum(features * attention.unsqueeze(-1), dim=1)
        # Identical projection in both controls; only the aggregation weights differ.
        maximum = weighted
        pooled = self.pool_projection(torch.cat([weighted, maximum], dim=1))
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
        # Avoid fp16 softmax rounding p(target) to one before focal weighting.
        logits = logits.float()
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
    complexity_class_weights: list[float],
    consistency_weight: float,
    return_components: bool = False,
) -> torch.Tensor:
    output = {key: value.float() for key, value in output.items()}
    loss = criterion(output["logits"], targets)
    if not hierarchical:
        return (loss, {"direct": loss}) if return_components else loss
    chd_targets = (targets > 0).float()
    chd_loss = F.binary_cross_entropy_with_logits(output["chd_logits"], chd_targets)
    chd_mask = targets > 0
    if chd_mask.any():
        complexity_targets = targets[chd_mask] - 1
        complexity_weights = output["logits"].new_tensor(complexity_class_weights)
        complexity_loss = F.cross_entropy(
            output["complexity_logits"][chd_mask], complexity_targets,
            weight=complexity_weights, reduction="none",
        ).sum() / targets.numel()
        direct_complexity = torch.softmax(output["logits"][chd_mask, 1:], dim=1)
        auxiliary_complexity = torch.softmax(
            output["complexity_logits"][chd_mask], dim=1
        )
        mixture = 0.5 * (direct_complexity + auxiliary_complexity)
        eps = torch.finfo(mixture.dtype).eps
        consistency_loss = 0.5 * (
            torch.sum(
                direct_complexity
                * (torch.log(direct_complexity.clamp_min(eps))
                   - torch.log(mixture.clamp_min(eps))),
                dim=1,
            ).mean()
            + torch.sum(
                auxiliary_complexity
                * (torch.log(auxiliary_complexity.clamp_min(eps))
                   - torch.log(mixture.clamp_min(eps))),
                dim=1,
            ).mean()
        )
    else:
        complexity_loss = loss.new_zeros(())
        consistency_loss = loss.new_zeros(())
    components = {"direct": loss, "chd_weighted": hierarchical_weight * chd_loss,
                  "complexity_weighted": hierarchical_weight * complexity_loss,
                  "consistency_weighted": consistency_weight * consistency_loss}
    total = sum(components.values())
    return (total, components) if return_components else total


def prediction_components(
    output: dict[str, torch.Tensor], hierarchical: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    direct = torch.softmax(output["logits"], dim=1)
    if not hierarchical:
        return direct, direct
    chd_probability = torch.sigmoid(output["chd_logits"])
    complexity = torch.softmax(output["complexity_logits"], dim=1)
    hierarchical_probability = torch.stack(
        [
            1.0 - chd_probability,
            chd_probability * complexity[:, 0],
            chd_probability * complexity[:, 1],
        ],
        dim=1,
    )
    return direct, hierarchical_probability


def prediction_probabilities(
    output: dict[str, torch.Tensor],
    hierarchical: bool,
    fusion_weight: float,
) -> torch.Tensor:
    direct, hierarchical_probability = prediction_components(output, hierarchical)
    return (1.0 - fusion_weight) * direct + fusion_weight * hierarchical_probability


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            value += mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean())
    return float(value)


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
    try:
        average_precision_per_class = average_precision_score(
            one_hot, probabilities, average=None
        )
        macro_average_precision = float(np.mean(average_precision_per_class))
    except ValueError:
        average_precision_per_class = np.full(3, np.nan)
        macro_average_precision = float("nan")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1, 2])
    specificity = []
    for index in range(3):
        true_negative = matrix.sum() - matrix[index, :].sum() - matrix[:, index].sum() + matrix[index, index]
        false_positive = matrix[:, index].sum() - matrix[index, index]
        specificity.append(true_negative / max(1, true_negative + false_positive))
    macro_f1 = float(np.mean(f1))
    minimum_recall = float(np.min(recall))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "macro_average_precision": macro_average_precision,
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "ece_15": expected_calibration_error(labels, probabilities, bins=15),
        "precision": precision,
        "recall": recall,
        "specificity": np.asarray(specificity),
        "f1_per_class": f1,
        "auc_per_class": auc_per_class,
        "average_precision_per_class": average_precision_per_class,
        "support": support,
        "confusion_matrix": matrix,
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
    model,
    loader,
    device,
    hierarchical: bool,
    fusion_weight: float,
    use_amp: bool,
    tta_hflip: bool = False,
    max_batches: int = 0,
):
    model.eval()
    labels: list[int] = []
    patient_ids: list[str] = []
    paths: list[str] = []
    probabilities: list[np.ndarray] = []
    direct_probabilities: list[np.ndarray] = []
    hierarchical_probabilities: list[np.ndarray] = []
    for batch_index, (images, targets, batch_patient_ids, batch_paths) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            output = model(images)
            direct, hierarchy = prediction_components(output, hierarchical)
            if tta_hflip:
                flipped = torch.flip(images, dims=(-1,))
                flipped_output = model(flipped)
                flipped_direct, flipped_hierarchy = prediction_components(
                    flipped_output, hierarchical
                )
                direct = 0.5 * (direct + flipped_direct)
                hierarchy = 0.5 * (hierarchy + flipped_hierarchy)
            probs = (1.0 - fusion_weight) * direct + fusion_weight * hierarchy
        labels.extend(targets.numpy().tolist())
        patient_ids.extend(batch_patient_ids)
        paths.extend(batch_paths)
        probabilities.extend(probs.cpu().numpy())
        direct_probabilities.extend(direct.cpu().numpy())
        hierarchical_probabilities.extend(hierarchy.cpu().numpy())
    patient_id_array, patient_y, patient_prob = aggregate_frames(
        labels, patient_ids, probabilities
    )
    direct_patient_ids, direct_patient_y, patient_direct_prob = aggregate_frames(
        labels, patient_ids, direct_probabilities
    )
    hierarchy_patient_ids, hierarchy_patient_y, patient_hierarchical_prob = aggregate_frames(
        labels, patient_ids, hierarchical_probabilities
    )
    if not (
        np.array_equal(patient_id_array, direct_patient_ids)
        and np.array_equal(patient_id_array, hierarchy_patient_ids)
        and np.array_equal(patient_y, direct_patient_y)
        and np.array_equal(patient_y, hierarchy_patient_y)
    ):
        raise RuntimeError("Fusion component patient order mismatch")
    frame_y = np.asarray(labels, dtype=np.int64)
    frame_prob = np.stack(probabilities)
    frame_direct_prob = np.stack(direct_probabilities)
    frame_hierarchical_prob = np.stack(hierarchical_probabilities)
    return {
        "patient_ids": patient_id_array,
        "patient_y": patient_y,
        "patient_prob": patient_prob,
        "patient_direct_prob": patient_direct_prob,
        "patient_hierarchical_prob": patient_hierarchical_prob,
        "patient_metrics": patient_metrics(patient_y, patient_prob),
        "frame_y": frame_y,
        "frame_prob": frame_prob,
        "frame_direct_prob": frame_direct_prob,
        "frame_hierarchical_prob": frame_hierarchical_prob,
        "frame_metrics": patient_metrics(frame_y, frame_prob),
        "frame_paths": np.asarray(paths),
    }


@torch.no_grad()
def evaluate_mil_model(
    model,
    loader,
    device,
    hierarchical: bool,
    fusion_weight: float,
    use_amp: bool,
    max_batches: int = 0,
    loss_args=None,
):
    model.eval()
    labels, patient_ids, probabilities = [], [], []
    direct_probabilities, hierarchical_probabilities = [], []
    loss_totals = {}
    criterion = None
    if loss_args is not None:
        criterion = FocalCrossEntropy(torch.tensor(loss_args.class_weights, device=device),
            loss_args.focal_gamma if loss_args.loss_type == "focal" else 0.0,
            loss_args.label_smoothing)
    for batch_index, (images, targets, batch_patient_ids) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            output = model(images)
            direct, hierarchy = prediction_components(output, hierarchical)
            probs = (1.0 - fusion_weight) * direct + fusion_weight * hierarchy
            if criterion is not None:
                _, parts = compute_loss(output, targets.to(device), criterion,
                    hierarchical, loss_args.hierarchical_weight,
                    loss_args.complexity_class_weights,
                    loss_args.hierarchical_consistency_weight, return_components=True)
                for key, value in parts.items():
                    loss_totals[key] = loss_totals.get(key, 0.0) + float(value) * len(targets)
        labels.extend(targets.numpy().tolist())
        patient_ids.extend(batch_patient_ids)
        probabilities.extend(probs.cpu().numpy())
        direct_probabilities.extend(direct.cpu().numpy())
        hierarchical_probabilities.extend(hierarchy.cpu().numpy())
    labels_array = np.asarray(labels, dtype=np.int64)
    probabilities_array = np.stack(probabilities)
    confidence = probabilities_array.max(axis=1)
    predictions = probabilities_array.argmax(axis=1)
    probability_diagnostics = {
        "nll": float(-np.log(probabilities_array[np.arange(len(labels_array)), labels_array].clip(1e-12)).mean()),
        "mean_confidence": float(confidence.mean()),
        "wrong_mean_confidence": float(confidence[predictions != labels_array].mean()) if np.any(predictions != labels_array) else 0.0,
    }
    return {
        "patient_ids": np.asarray(patient_ids),
        "patient_y": labels_array,
        "patient_prob": probabilities_array,
        "patient_direct_prob": np.stack(direct_probabilities),
        "patient_hierarchical_prob": np.stack(hierarchical_probabilities),
        "patient_metrics": patient_metrics(labels_array, probabilities_array),
        "loss_components": {key: value / len(labels) for key, value in loss_totals.items()},
        "probability_diagnostics": probability_diagnostics,
    }


def apply_fusion_weight(result: dict, fusion_weight: float) -> dict:
    """Recombine cached heads without another model forward pass."""
    selected = dict(result)
    selected["patient_prob"] = (
        (1.0 - fusion_weight) * result["patient_direct_prob"]
        + fusion_weight * result["patient_hierarchical_prob"]
    )
    selected["patient_metrics"] = patient_metrics(
        selected["patient_y"], selected["patient_prob"]
    )
    if "frame_direct_prob" in result:
        selected["frame_prob"] = (
            (1.0 - fusion_weight) * result["frame_direct_prob"]
            + fusion_weight * result["frame_hierarchical_prob"]
        )
        selected["frame_metrics"] = patient_metrics(
            selected["frame_y"], selected["frame_prob"]
        )
    selected["fusion_weight"] = float(fusion_weight)
    return selected


def select_validation_fusion(result: dict, candidates: list[float]) -> tuple[dict, dict]:
    """Choose a prespecified fusion candidate by the patient selection score."""
    evaluations = []
    selected_result = None
    selected_key = None
    for weight in candidates:
        candidate_result = apply_fusion_weight(result, float(weight))
        metrics = candidate_result["patient_metrics"]
        key = (metrics["selection_score"], metrics["macro_f1"], metrics["min_recall"])
        evaluations.append({"fusion_weight": float(weight), "metrics": metrics})
        if selected_key is None or key > selected_key:
            selected_key = key
            selected_result = candidate_result
    assert selected_result is not None
    report = {
        "selection_split": "validation",
        "test_split_opened": False,
        "objective": "0.7*patient_macro_f1+0.3*minimum_class_recall",
        "candidate_weights_prespecified": [float(value) for value in candidates],
        "selected_fusion_weight": selected_result["fusion_weight"],
        "selected_validation_metrics": selected_result["patient_metrics"],
        "candidates": evaluations,
    }
    return selected_result, report


def configure_mil_encoder_for_epoch(model, args, epoch: int) -> None:
    if args.mode != "mil":
        return
    immediate_full_training = args.train_encoder_in_mil
    progressive_training = (
        args.mil_unfreeze_epoch >= 0 and epoch >= args.mil_unfreeze_epoch
    )
    if immediate_full_training:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = True
        model.train_encoder = True
        status = "all encoder stages trainable"
    elif progressive_training:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
        feature_stages = list(model.encoder.features.children())
        for stage in feature_stages[-args.mil_unfreeze_stages:]:
            for parameter in stage.parameters():
                parameter.requires_grad = True
        for module in (model.encoder.norm, model.encoder.cbam4):
            for parameter in module.parameters():
                parameter.requires_grad = True
        model.train_encoder = True
        status = f"last {args.mil_unfreeze_stages} encoder stages trainable"
    else:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
        model.train_encoder = False
        status = "encoder frozen"
    if getattr(model, "_encoder_training_status", None) != status:
        print(f"MIL epoch {epoch + 1}: {status}", flush=True)
        model._encoder_training_status = status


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
    configure_mil_encoder_for_epoch(model, args, epoch)
    if args.mode == "mil":
        # Keep normalization buffers of the pretrained encoder fixed for small bags.
        model.encoder.eval()
    # Re-seed workers and shuffle order by epoch, including after a restart.
    loader.generator.manual_seed(args.active_seed + epoch * 100003)
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    component_totals = {}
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
                loss, parts = compute_loss(
                    output, targets, criterion, args.hierarchical,
                    args.hierarchical_weight,
                    args.complexity_class_weights,
                    args.hierarchical_consistency_weight,
                    return_components=True,
                )
                for key, value in parts.items():
                    component_totals[key] = component_totals.get(key, 0.0) + float(value.detach()) * targets.size(0)
                if supcon is not None:
                    loss = loss + 0.15 * supcon(output["projection"], targets)
            else:
                first, second, weight = mixed_targets
                loss = weight * criterion(output["logits"], first)
                loss = loss + (1.0 - weight) * criterion(output["logits"], second)
            effective_steps = min(len(loader), args.debug_max_train_batches or len(loader))
            window_start = (step // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, effective_steps - window_start)
            scaled_loss = loss / window_size
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch + 1}, batch {step}")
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
    args.epoch_loss_components = {key: value / total for key, value in component_totals.items()}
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
        encoder_lr = args.mil_encoder_lr if args.mode == "mil" else args.encoder_lr
        groups.append({"params": encoder_parameters, "lr": encoder_lr})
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


def load_frame_initialization(model: AttentionMILClassifier, checkpoint_path: str) -> None:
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
    heads_state = {
        key.removeprefix("heads."): value
        for key, value in state.items()
        if key.startswith("heads.")
    }
    missing, unexpected = model.heads.load_state_dict(heads_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Frame heads mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )



class FullFeatureDataset(Dataset):
    """One complete examination per item; frame order has no temporal meaning."""
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        item = torch.load(entry["cache"], map_location="cpu", weights_only=False)
        features = item["features"].float()
        if features.ndim != 2 or features.shape[0] != entry["frames"]:
            raise RuntimeError("Feature cache shape mismatch")
        if not torch.isfinite(features).all():
            raise RuntimeError("Nonfinite cached features")
        return features, entry["label"], entry["patient_id"]


def frozen_source(args, seed):
    path = Path(args.frame_checkpoint.format(seed=seed)).resolve()
    digest = sha256_file(str(path))
    record = Path(args.run_dir) / f"encoder_source_seed_{seed}.json"
    payload = {"checkpoint": str(path), "sha256": digest}
    if record.exists():
        previous = json.loads(record.read_text())
        if previous != payload:
            raise RuntimeError("Frame checkpoint changed. Use a completed frozen frame run and a new MIL run directory.")
    else:
        with record.open("x") as handle:
            json.dump(payload, handle, indent=2)
    return path, digest


def build_loaders(records_by_split, args, seed):
    # Loader construction must not consume the training RNG on a cache miss.
    rng = capture_rng_state()
    try:
        return build_feature_loaders(records_by_split, args, seed)
    finally:
        restore_rng_state(rng)


def build_feature_loaders(records_by_split, args, seed):
    path, checkpoint_digest = frozen_source(args, seed)
    source = torch.load(path, map_location="cpu", weights_only=False)
    config = source.get("args", {})
    if config.get("mode") != "frame":
        raise RuntimeError("Feature extraction requires a frame checkpoint")
    if Path(config.get("data_dir", "")).resolve() != Path(args.data_dir).resolve():
        raise RuntimeError("Frame/MIL data_dir mismatch: verify split provenance before training")
    if config.get("architecture") != args.architecture or config.get("img_size") != args.img_size:
        raise RuntimeError("Frame/MIL architecture or input size mismatch")
    encoder = ConvNeXtEncoder(pretrained=False, use_cbam=args.architecture == "cbam")
    state = {k.removeprefix("encoder."): v for k, v in source["model_state_dict"].items()
             if k.startswith("encoder.")}
    encoder.load_state_dict(state, strict=True)
    del source, state
    encoder.eval().requires_grad_(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    signature = {"checkpoint_sha256": checkpoint_digest, "image_size": args.img_size,
                 "architecture": args.architecture, "transform": "letterbox-imagenet-no-augmentation-v1",
                 "torch": torch.__version__, "feature_precision": "float32-no-autocast"}
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    root = Path(args.feature_cache_dir).resolve() / cache_id
    root.mkdir(parents=True, exist_ok=True)
    transform = build_transform(args.img_size, False, args.profile, hflip_probability=0)
    # During development only train/val pixels enter the encoder.
    requested = ["train", "val"]
    status = Path(args.run_dir) / "LOCKED_INTERNAL_TEST_STATUS.json"
    if args.evaluate_test and status.exists():
        requested.append("test")
    loaders = {}
    for split in requested:
        grouped = defaultdict(list)
        for record in records_by_split[split]:
            grouped[record.patient_id].append(record)
        entries = []
        for index, (pid, items) in enumerate(sorted(grouped.items())):
            items = sorted(items, key=lambda item: item.path)
            content = [(str(Path(r.path).resolve()), sha256_file(r.path)) for r in items]
            key = hashlib.sha256(json.dumps(content).encode()).hexdigest()
            target = root / f"{key}.pth"
            valid = False
            if target.exists():
                try:
                    cached = torch.load(target, map_location="cpu", weights_only=False)
                    valid = (cached.get("signature") == signature
                             and cached.get("content") == content
                             and cached["features"].shape == (len(items), encoder.feature_dim)
                             and bool(torch.isfinite(cached["features"]).all()))
                    del cached
                except (EOFError, RuntimeError, OSError, KeyError):
                    valid = False
            if not valid:
                pieces = []
                with torch.inference_mode():
                    for start in range(0, len(items), args.feature_batch_size):
                        images = []
                        for item in items[start:start + args.feature_batch_size]:
                            with Image.open(item.path) as image:
                                images.append(transform(image.convert("RGB")))
                        features = encoder(torch.stack(images).to(device)).float().cpu()
                        if not torch.isfinite(features).all():
                            raise FloatingPointError("Nonfinite encoder features")
                        pieces.append(features)
                atomic_torch_save({"signature": signature, "content": content,
                                   "features": torch.cat(pieces)}, target)
            entries.append({"cache": str(target), "patient_id": pid,
                            "label": items[0].label, "frames": len(items)})
            if index % 25 == 0 or index + 1 == len(grouped):
                print(f"Feature cache {split}: {index + 1}/{len(grouped)} patients", flush=True)
        manifest = Path(args.run_dir) / f"feature_manifest_seed_{seed}_{split}.json"
        with manifest.open("w") as handle:
            json.dump({"signature": signature, "patients": entries}, handle, indent=2)
        loaders[split] = DataLoader(FullFeatureDataset(entries), batch_size=1,
                                  shuffle=split == "train", num_workers=0,
                                  generator=torch.Generator().manual_seed(seed))
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return loaders["train"], loaders["val"], loaders.get("test")


def build_image_loaders(records_by_split, args, seed):
    train_transform = build_transform(
        args.img_size, train=True, profile=args.profile,
        hflip_probability=args.hflip_probability,
    )
    eval_transform = build_transform(
        args.img_size, train=False, profile=args.profile,
        hflip_probability=args.hflip_probability,
    )
    common = {
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": False,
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
            batch_size=args.eval_batch_size,
            shuffle=False,
            **common,
        )
        test_loader = DataLoader(
            FrameDataset(records_by_split["test"], eval_transform),
            batch_size=args.eval_batch_size,
            shuffle=False,
            **common,
        )
    else:
        evaluation_frames = 0 if args.eval_all_mil_frames else args.frames_per_patient
        evaluation_batch_size = 1 if evaluation_frames == 0 else args.eval_batch_size
        train_dataset = PatientDataset(
            records_by_split["train"], train_transform,
            args.frames_per_patient, True, seed, sampling=args.mil_sampling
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
                evaluation_frames, False, seed, sampling=args.mil_sampling
            ),
            batch_size=evaluation_batch_size,
            shuffle=False,
            **common,
        )
        test_loader = DataLoader(
            PatientDataset(
                records_by_split["test"], eval_transform,
                evaluation_frames, False, seed, sampling=args.mil_sampling
            ),
            batch_size=evaluation_batch_size,
            shuffle=False,
            **common,
        )
    return train_loader, val_loader, test_loader


def make_model(args, seed: int | None = None):
    if args.profile == "v12_repro":
        return V12ConvNeXtCBAM()
    if args.mode == "frame":
        return FrameClassifier(args.architecture)
    model = AttentionMILClassifier(
        train_encoder=args.train_encoder_in_mil,
        frame_chunk=args.mil_frame_chunk,
        architecture=args.architecture,
    )
    model.pooling = args.pooling
    if not args.eval_only:
        checkpoint_path = args.frame_checkpoint
        if "{seed}" in checkpoint_path:
            if seed is None:
                raise RuntimeError("MIL frame checkpoint template requires a seed")
            checkpoint_path = checkpoint_path.format(seed=seed)
        load_frame_initialization(model, checkpoint_path)
    if not args.train_encoder_in_mil and args.mil_unfreeze_epoch < 0:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False
    return model


def evaluate_for_mode(
    model, loader, device, args, final: bool = False,
    fusion_weight: float | None = None,
):
    del final
    if fusion_weight is None:
        fusion_weight = args.hierarchical_fusion_weight
    if args.mode == "frame":
        return evaluate_frame_model(
            model, loader, device,
            hierarchical=args.hierarchical,
            fusion_weight=fusion_weight,
            use_amp=device.type == "cuda" and args.profile != "v12_repro",
            tta_hflip=args.tta_hflip,
            max_batches=args.debug_max_eval_batches,
        )
    return evaluate_mil_model(
        model, loader, device,
        hierarchical=args.hierarchical,
        fusion_weight=fusion_weight,
        use_amp=device.type == "cuda" and args.profile != "v12_repro",
        max_batches=args.debug_max_eval_batches,
        loss_args=args,
    )


def validation_fusion_path(run_dir: Path, seed: int) -> Path:
    return run_dir / f"seed_{seed}" / "validation_fusion_selection.json"


def selected_validation_metrics_path(run_dir: Path, seed: int) -> Path:
    return run_dir / f"seed_{seed}" / "selected_validation_metrics.json"


def select_checkpoint_fusion_on_validation(
    records_by_split, args, seed: int, checkpoint_path: Path,
    run_dir: Path, device,
) -> dict:
    """Tune only a prespecified fusion grid on validation and persist the choice."""
    set_seed(seed)
    _, val_loader, _ = build_loaders(records_by_split, args, seed)
    model = make_model(args, seed=seed).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    expected_metrics = checkpoint["val_patient_metrics"]
    del checkpoint
    base_result = evaluate_for_mode(
        model, val_loader, device, args, final=False,
        fusion_weight=args.hierarchical_fusion_weight,
    )
    actual_metrics = base_result["patient_metrics"]
    consistency = {"fusion_weight": args.hierarchical_fusion_weight,
        "same_confusion_matrix": expected_metrics["confusion_matrix"] == actual_metrics["confusion_matrix"].tolist(),
        "macro_f1_difference": actual_metrics["macro_f1"] - expected_metrics["macro_f1"]}
    with (run_dir / f"evaluation_consistency_seed_{seed}.json").open("w") as handle:
        json.dump(json_ready(consistency), handle, indent=2)
    if not consistency["same_confusion_matrix"] or abs(consistency["macro_f1_difference"]) > 1e-8:
        raise RuntimeError("Checkpoint re-evaluation changed at the SAME fusion weight; inspect evaluation_consistency report")
    candidates = (
        args.validation_fusion_weights
        if args.select_fusion_on_validation
        else [args.hierarchical_fusion_weight]
    )
    selected_result, report = select_validation_fusion(base_result, candidates)
    report.update(
        {
            "seed": seed,
            "checkpoint_path": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256_file(str(checkpoint_path.resolve())),
            "script_version": SCRIPT_VERSION,
        }
    )
    fusion_path = validation_fusion_path(run_dir, seed)
    metrics_path = selected_validation_metrics_path(run_dir, seed)
    fusion_path.parent.mkdir(parents=True, exist_ok=True)
    with fusion_path.open("w") as handle:
        json.dump(json_ready(report), handle, indent=2)
    with metrics_path.open("w") as handle:
        json.dump(json_ready(selected_result["patient_metrics"]), handle, indent=2)
    save_predictions(run_dir / f"validation_predictions_seed_{seed}.npz", selected_result)
    attention_path = run_dir / f"validation_frame_weights_seed_{seed}.csv"
    model.eval()
    with attention_path.open("w", newline="") as handle, torch.no_grad():
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "label", "frame_path", "weight", "pooling"])
        for entry in val_loader.dataset.entries:
            cached = torch.load(entry["cache"], map_location="cpu", weights_only=False)
            output = model(cached["features"].float().unsqueeze(0).to(device))
            weights = output["attention"][0].float().cpu().tolist()
            for (frame_path, _), weight in zip(cached["content"], weights):
                writer.writerow([entry["patient_id"], entry["label"], frame_path,
                                 weight, args.pooling])
    log_metrics(
        f"validation-selected fusion seed={seed} "
        f"weight={selected_result['fusion_weight']:.2f}",
        selected_result["patient_metrics"],
    )
    del model, val_loader, base_result, selected_result
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def load_validation_selected_fusion(run_dir: Path, seed: int, args) -> float:
    if not args.select_fusion_on_validation:
        return float(args.hierarchical_fusion_weight)
    path = validation_fusion_path(run_dir, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"Validation-selected fusion weight is missing: {path}. "
            "Do not search fusion weights on the test split."
        )
    with path.open() as handle:
        report = json.load(handle)
    return float(report["selected_fusion_weight"])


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
    args.active_seed = seed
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
    model = make_model(args, seed=seed).to(device)
    if wandb_run is not None and args.wandb_watch:
        wandb_run.watch(model, log="gradients", log_freq=100)
    class_weights = torch.tensor(args.class_weights, device=device)
    if args.profile == "v12_repro":
        criterion = V12FocalLoss(
            class_weights, args.focal_gamma, args.label_smoothing
        )
    else:
        gamma = args.focal_gamma if args.loss_type == "focal" else 0.0
        criterion = FocalCrossEntropy(
            class_weights, gamma, args.label_smoothing
        )
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and args.profile != "v12_repro"
    )
    ema = (
        ExponentialMovingAverage(model, decay=args.ema_decay)
        if args.ema_decay > 0.0
        else None
    )
    start_epoch, best_score, patience_count = 0, -1.0, 0
    best_patient_score, best_frame_f1 = -1.0, -1.0
    history = []
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_score = checkpoint["best_score"]
        patience_count = checkpoint["patience_count"]
        best_patient_score = checkpoint.get("best_patient_score", -1.0)
        best_frame_f1 = checkpoint.get("best_frame_f1", -1.0)
        if ema is not None and checkpoint.get("ema_state_dict") is not None:
            ema.load_state_dict(
                {
                    name: value.to(device)
                    for name, value in checkpoint["ema_state_dict"].items()
                }
            )
        history = checkpoint.get("history", [])
        if "rng_state" in checkpoint:
            restore_rng_state(checkpoint["rng_state"])
        del checkpoint
        print(f"Seed {seed}: resumed at epoch {start_epoch}", flush=True)

    already_stopped = args.resume and patience_count >= args.patience
    if already_stopped:
        print(
            f"Seed {seed}: checkpoint already met early-stopping criterion; "
            "training is not extended.",
            flush=True,
        )

    if not args.resume:
        initial_rng = capture_rng_state()
        initial = evaluate_for_mode(model, val_loader, device, args)
        restore_rng_state(initial_rng)
        save_predictions(seed_dir / "validation_before_training.npz", initial)
        with (seed_dir / "initial_validation.json").open("w") as handle:
            json.dump(json_ready({"metrics": initial["patient_metrics"],
                "loss_components": initial.get("loss_components", {}),
                "fusion_weight": args.hierarchical_fusion_weight}), handle, indent=2)
        log_metrics(f"seed={seed} before training", initial["patient_metrics"])

    for epoch in range(start_epoch, args.epochs) if not already_stopped else ():
        started = time.time()
        used_lrs = [group["lr"] for group in optimizer.param_groups]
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
            "head_lr_used": used_lrs[-1],
            "selection_fusion_weight": args.hierarchical_fusion_weight,
            **{f"train_loss_{key}": value for key, value in args.epoch_loss_components.items()},
            **{f"val_loss_{key}": value for key, value in validation.get("loss_components", {}).items()},
            **{f"val_probability_{key}": value for key, value in validation.get("probability_diagnostics", {}).items()},
        }
        for weight, name in [(0.0, "direct"), (1.0, "hierarchical")]:
            head_metrics = apply_fusion_weight(validation, weight)["patient_metrics"]
            row.update({f"val_{name}_f1": head_metrics["macro_f1"],
                        f"val_{name}_simple_recall": head_metrics["recall"][1],
                        f"val_{name}_complex_recall": head_metrics["recall"][2]})
        if epoch == 0 or primary_score > best_score:
            save_predictions(seed_dir / f"validation_epoch_{epoch + 1}.npz", validation)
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
            atomic_torch_save(checkpoint_payload, best_patient_path)
            if ema is not None:
                ema.restore()
        if frame_metrics["macro_f1"] > best_frame_f1:
            best_frame_f1 = frame_metrics["macro_f1"]
            if ema is not None:
                ema.apply()
            checkpoint_payload["model_state_dict"] = model.state_dict()
            atomic_torch_save(checkpoint_payload, best_frame_path)
            if ema is not None:
                ema.restore()
        if primary_score > best_score:
            best_score = primary_score
            patience_count = 0
        else:
            patience_count += 1
        atomic_torch_save(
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
                "rng_state": capture_rng_state(),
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
        result_files = [history_path]
        if args.wandb_log_model:
            result_files.append(best_path)
        log_wandb_result_artifact(
            args,
            wandb_run,
            run_dir,
            f"v18-seed-{seed}-results",
            result_files,
            "V18 per-seed training curve and validation-selected result files; "
            "no patient images or prediction arrays.",
        )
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
    """Patient-level stratified percentile bootstrap confidence intervals."""
    rng = np.random.default_rng(seed)
    values = defaultdict(list)
    class_indices = [np.flatnonzero(labels == index) for index in range(3)]
    if any(len(indices) == 0 for indices in class_indices):
        raise RuntimeError("Bootstrap requires all three classes")
    for _ in range(repeats):
        indices = np.concatenate(
            [rng.choice(items, size=len(items), replace=True) for items in class_indices]
        )
        rng.shuffle(indices)
        metrics = patient_metrics(labels[indices], probabilities[indices])
        for name in (
            "accuracy", "balanced_accuracy", "mcc", "macro_f1", "macro_auc",
            "macro_average_precision", "brier_score", "ece_15", "min_recall",
        ):
            values[name].append(metrics[name])
        for index, class_name in enumerate(CLASS_NAMES):
            values[f"{class_name.lower()}_recall"].append(metrics["recall"][index])
            values[f"{class_name.lower()}_specificity"].append(
                metrics["specificity"][index]
            )
            values[f"{class_name.lower()}_f1"].append(metrics["f1_per_class"][index])
            values[f"{class_name.lower()}_auc"].append(metrics["auc_per_class"][index])
    point = patient_metrics(labels, probabilities)
    point_estimates = {
        "accuracy": point["accuracy"],
        "balanced_accuracy": point["balanced_accuracy"],
        "mcc": point["mcc"],
        "macro_f1": point["macro_f1"],
        "macro_auc": point["macro_auc"],
        "macro_average_precision": point["macro_average_precision"],
        "brier_score": point["brier_score"],
        "ece_15": point["ece_15"],
        "min_recall": point["min_recall"],
    }
    for index, class_name in enumerate(CLASS_NAMES):
        key = class_name.lower()
        point_estimates[f"{key}_recall"] = point["recall"][index]
        point_estimates[f"{key}_specificity"] = point["specificity"][index]
        point_estimates[f"{key}_f1"] = point["f1_per_class"][index]
        point_estimates[f"{key}_auc"] = point["auc_per_class"][index]
    return {
        name: {
            "estimate": float(point_estimates[name]),
            "lower_95": float(np.percentile(samples, 2.5)),
            "upper_95": float(np.percentile(samples, 97.5)),
        }
        for name, samples in values.items()
    }


def summarize_seed_metrics(metrics_by_seed: dict[int, dict]) -> dict:
    scalar_names = (
        "accuracy", "balanced_accuracy", "mcc", "macro_f1", "macro_auc",
        "macro_average_precision", "brier_score", "ece_15", "min_recall",
    )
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
    for metric_name in ("specificity", "f1_per_class", "auc_per_class"):
        stacked = np.stack(
            [metrics[metric_name] for metrics in metrics_by_seed.values()]
        )
        summary[metric_name] = {
            class_name.lower(): {
                "mean": float(stacked[:, index].mean()),
                "std": float(stacked[:, index].std(ddof=1)) if len(stacked) > 1 else 0.0,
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
    if (run_dir / "config.json").exists() and not (args.resume or args.eval_only):
        raise RuntimeError(
            "Run directory is already initialized. Use --resume, --eval_only, "
            "or choose a new --run_dir."
        )
    if args.eval_only or args.resume:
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
        current_source_sha256 = sha256_file(str(Path(__file__).resolve()))
        recorded_source_sha256 = training_config.get("source_sha256")
        if recorded_source_sha256 and recorded_source_sha256 != current_source_sha256:
            raise RuntimeError(
                "Source changed since this run started. Resume/evaluate with the "
                "recorded training_source_snapshot.py instead."
            )
        for name in (
            "data_dir", "mode", "architecture", "img_size", "seeds", "epochs",
            "patience", "batch_size", "eval_batch_size", "grad_accum",
            "encoder_lr", "head_lr", "weight_decay", "warmup_epochs",
            "focal_gamma", "label_smoothing", "loss_type", "class_weights",
            "complexity_class_weights",
            "frames_per_patient_epoch", "frames_per_patient", "mil_frame_chunk",
            "mil_sampling", "mil_unfreeze_epoch", "mil_encoder_lr",
            "mil_unfreeze_stages",
            "hierarchical", "hierarchical_weight", "hierarchical_fusion_weight",
            "hierarchical_consistency_weight", "validation_fusion_weights",
            "select_fusion_on_validation",
            "ema_decay", "frame_checkpoint", "train_encoder_in_mil",
            "tta_hflip", "hflip_probability", "eval_all_mil_frames",
            "audit_exact_duplicates", "pooling", "feature_cache_dir", "feature_batch_size",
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
    with (run_dir / "runtime_provenance.json").open("w") as handle:
        json.dump(runtime_provenance(), handle, indent=2)

    records_by_split = {
        split: scan_split(Path(args.data_dir), split)
        for split in ("train", "val", "test")
    }
    audit = audit_splits(records_by_split)
    with (run_dir / "data_split_audit.json").open("w") as handle:
        json.dump(json_ready(audit), handle, indent=2)
    if args.audit_exact_duplicates:
        duplicate_audit = audit_exact_duplicate_leakage(records_by_split)
        with (run_dir / "exact_duplicate_audit.json").open("w") as handle:
            json.dump(json_ready(duplicate_audit), handle, indent=2)
        if duplicate_audit["cross_split_duplicate_groups"]:
            raise RuntimeError(
                "Exact image leakage across splits; see exact_duplicate_audit.json"
            )
    config_name = "evaluation_config.json" if args.eval_only else "config.json"
    config_path = run_dir / config_name
    if not (args.resume and config_path.exists()):
        with config_path.open("w") as handle:
            json.dump(
                {
                    **vars(args),
                    "script_version": SCRIPT_VERSION,
                    "source_sha256": sha256_file(str(source_path)),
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
                        "brightness": 0.3 if args.profile == "v12_repro" else 0.15,
                        "contrast": 0.3 if args.profile == "v12_repro" else 0.15,
                        "horizontal_flip_probability": args.hflip_probability,
                        "letterbox": args.profile in (
                            "paper_v17", "paper_v18", "paper_v18_1", "paper_v18_2"
                        ),
                    },
                },
                handle,
                indent=2,
            )

    if args.audit_only:
        print(f"Audit complete: {run_dir}", flush=True)
        return

    if args.validation_sweep_checkpoint:
        sweep_report = {}
        for seed in args.seeds:
            checkpoint_path = Path(
                args.validation_sweep_checkpoint.format(seed=seed)
            ).resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Validation sweep checkpoint not found: {checkpoint_path}"
                )
            report = select_checkpoint_fusion_on_validation(
                records_by_split, args, seed, checkpoint_path, run_dir, device
            )
            sweep_report[str(seed)] = report
        sweep_report_path = run_dir / "validation_only_fusion_sweep_report.json"
        with sweep_report_path.open("w") as handle:
            json.dump(json_ready(sweep_report), handle, indent=2)
        aggregate_run = init_wandb_aggregate(
            args, run_dir, records_by_split, job_type="validation_fusion_sweep"
        )
        if aggregate_run is not None:
            for seed in args.seeds:
                report = sweep_report[str(seed)]
                aggregate_run.log(
                    {
                        f"validation_fusion/seed_{seed}_weight": report[
                            "selected_fusion_weight"
                        ],
                        **wandb_best_payload(
                            f"validation_fusion_seed_{seed}",
                            report["selected_validation_metrics"],
                        ),
                    }
                )
            log_wandb_result_artifact(
                args,
                aggregate_run,
                run_dir,
                "v18-1-validation-fusion-sweep",
                [
                    sweep_report_path,
                    config_path,
                    run_dir / "data_split_audit.json",
                    run_dir / "runtime_provenance.json",
                    *[validation_fusion_path(run_dir, seed) for seed in args.seeds],
                    *[
                        selected_validation_metrics_path(run_dir, seed)
                        for seed in args.seeds
                    ],
                ],
                "V18.1 validation-only fusion sweep over prespecified candidates; "
                "test and external validation remain locked.",
            )
            aggregate_run.finish()
        print(
            f"Validation-only fusion sweep complete: {sweep_report_path}",
            flush=True,
        )
        return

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

    fusion_reports = {}
    if args.select_fusion_on_validation:
        for seed, best_path in trained:
            fusion_reports[seed] = select_checkpoint_fusion_on_validation(
                records_by_split, args, seed, best_path, run_dir, device
            )

    if not args.evaluate_test:
        development_report = {}
        for seed, best_path in trained:
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            validation_metrics = checkpoint["val_patient_metrics"]
            selected_fusion_weight = args.hierarchical_fusion_weight
            if seed in fusion_reports:
                validation_metrics = fusion_reports[seed]["selected_validation_metrics"]
                selected_fusion_weight = fusion_reports[seed]["selected_fusion_weight"]
            development_report[str(seed)] = {
                "best_epoch": checkpoint["epoch"],
                "best_selection_score": checkpoint["best_score"],
                "checkpoint_validation_patient_metrics": checkpoint[
                    "val_patient_metrics"
                ],
                "selected_fusion_weight": selected_fusion_weight,
                "validation_patient_metrics": validation_metrics,
                "fusion_selected_on_validation_only": seed in fusion_reports,
            }
        with (run_dir / "development_validation_only_report.json").open("w") as handle:
            json.dump(json_ready(development_report), handle, indent=2)
        aggregate_run = init_wandb_aggregate(
            args, run_dir, records_by_split, job_type="development_summary"
        )
        if aggregate_run is not None:
            for seed, best_path in trained:
                checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
                validation_metrics = development_report[str(seed)][
                    "validation_patient_metrics"
                ]
                payload = {
                    f"development/seed_{seed}_best_epoch": checkpoint["epoch"],
                    f"development/seed_{seed}_primary_score": checkpoint["best_score"],
                    f"development/seed_{seed}_selected_fusion_weight": (
                        development_report[str(seed)]["selected_fusion_weight"]
                    ),
                }
                payload.update(
                    wandb_best_payload(
                        f"development_seed_{seed}", validation_metrics
                    )
                )
                aggregate_run.log(payload)
            history_files = [
                run_dir / f"seed_{seed}" / "history.csv" for seed, _ in trained
            ]
            log_wandb_result_artifact(
                args,
                aggregate_run,
                run_dir,
                "v18-development-results",
                [
                    run_dir / "development_validation_only_report.json",
                    config_path,
                    run_dir / "data_split_audit.json",
                    run_dir / "runtime_provenance.json",
                    *history_files,
                    *[validation_fusion_path(run_dir, seed) for seed, _ in trained],
                    *[
                        selected_validation_metrics_path(run_dir, seed)
                        for seed, _ in trained
                    ],
                ],
                "V18.1 development-only validation report, validation-selected "
                "fusion, audit files, and training "
                "curves; internal test remains locked.",
            )
            aggregate_run.finish()
        print("Development run complete; test split remains locked.", flush=True)
        return

    test_status_path = run_dir / "LOCKED_INTERNAL_TEST_STATUS.json"
    if test_status_path.exists():
        raise RuntimeError(
            f"Internal test was already opened for this run: {test_status_path}"
        )
    with test_status_path.open("x") as handle:
        json.dump(
            {
                "status": "started",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "script_version": SCRIPT_VERSION,
                "source_sha256": sha256_file(str(source_path)),
                "seeds": args.seeds,
            },
            handle,
            indent=2,
        )

    metrics_by_seed = {}
    results_by_seed = {}
    for seed, best_path in trained:
        print(f"\n===== FINAL INTERNAL TEST SEED {seed} =====", flush=True)
        set_seed(seed)
        _, _, test_loader = build_loaders(records_by_split, args, seed)
        model = make_model(args, seed=seed).to(device)
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        del checkpoint
        selected_fusion_weight = load_validation_selected_fusion(
            run_dir, seed, args
        )
        result = evaluate_for_mode(
            model, test_loader, device, args, final=True,
            fusion_weight=selected_fusion_weight,
        )
        result["fusion_weight"] = selected_fusion_weight
        metrics_by_seed[seed] = result["patient_metrics"]
        results_by_seed[seed] = result
        log_metrics(f"test seed={seed}", result["patient_metrics"])
        test_run = init_wandb_seed(
            args, run_dir, seed, records_by_split, job_type="locked_test_evaluation"
        )
        if test_run is not None:
            test_run.log(wandb_best_payload("test", result["patient_metrics"]))
            test_run.summary["test/selected_fusion_weight"] = selected_fusion_weight
            test_run.summary["evaluation_locked"] = True
            test_run.summary["external_validation_evaluated"] = False
            test_run.finish()
        save_predictions(run_dir / f"test_predictions_seed_{seed}.npz", result)
        with (run_dir / f"test_metrics_seed_{seed}.json").open("w") as handle:
            json.dump(
                json_ready(
                    {
                        **result["patient_metrics"],
                        "validation_selected_fusion_weight": selected_fusion_weight,
                    }
                ),
                handle,
                indent=2,
            )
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
        "validation_selected_fusion_weights": {
            str(seed): results_by_seed[seed]["fusion_weight"] for seed in args.seeds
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
    with test_status_path.open("w") as handle:
        json.dump(
            {
                "status": "completed",
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "script_version": SCRIPT_VERSION,
                "source_sha256": sha256_file(str(source_path)),
                "seeds": args.seeds,
                "final_report": str(run_dir / "final_report.json"),
            },
            handle,
            indent=2,
        )
    aggregate_run = init_wandb_aggregate(
        args, run_dir, records_by_split, job_type="locked_test_summary"
    )
    if aggregate_run is not None:
        aggregate_run.log(wandb_best_payload("test/ensemble", ensemble_metrics))
        aggregate_run.summary["test/ensemble_macro_f1"] = ensemble_metrics["macro_f1"]
        aggregate_run.summary["test/ensemble_macro_auc"] = ensemble_metrics["macro_auc"]
        aggregate_run.summary["test/ensemble_accuracy"] = ensemble_metrics["accuracy"]
        result_files = [
            run_dir / "final_report.json",
            test_status_path,
            config_path,
            run_dir / "data_split_audit.json",
            run_dir / "runtime_provenance.json",
        ]
        result_files.extend(
            run_dir / f"test_metrics_seed_{seed}.json" for seed in args.seeds
        )
        result_files.extend(
            run_dir / f"bootstrap_ci_seed_{seed}.json" for seed in args.seeds
        )
        result_files.extend(
            run_dir / f"seed_{seed}" / "history.csv" for seed in args.seeds
        )
        result_files.extend(
            validation_fusion_path(run_dir, seed) for seed in args.seeds
        )
        result_files.extend(
            selected_validation_metrics_path(run_dir, seed) for seed in args.seeds
        )
        if (run_dir / "exact_duplicate_audit.json").is_file():
            result_files.append(run_dir / "exact_duplicate_audit.json")
        log_wandb_result_artifact(
            args,
            aggregate_run,
            run_dir,
            "v18-final-results",
            result_files,
            "V18 final locked internal-test report, per-seed metrics, bootstrap "
            "confidence intervals, audits, and training curves; no images or "
            "patient-level prediction arrays.",
        )
        aggregate_run.finish()
    print(f"Final report: {run_dir / 'final_report.json'}", flush=True)


if __name__ == "__main__":
    main()
