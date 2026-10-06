"""Verified v18.4 core (original source SHA256 731c903c2f6974f553be38c187d2d5830078085f2bea5ea44def841e8d54d54f).
The original loss, patient sampling, CBAM and parameter-only EMA are retained.
This is NOT a new loss formulation. Microbatch conditional-JS semantics are unchanged.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.models import convnext_base, ConvNeXt_Base_Weights
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
CLASS_NAMES = ('Normal', 'Simple', 'Complex')
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FrameRecord:
    path: str
    label: int
    patient_id: str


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


class FocalCrossEntropy(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float, smoothing: float):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.smoothing)
        probabilities = torch.softmax(logits, dim=1)
        pt = probabilities.gather(1, targets[:, None]).squeeze(1)
        weights = self.alpha[targets] * (1.0 - pt).pow(self.gamma)
        return (weights * ce).mean()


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


def compute_loss(
    output: dict[str, torch.Tensor],
    targets: torch.Tensor,
    criterion: nn.Module,
    hierarchical: bool,
    hierarchical_weight: float,
    complexity_class_weights: list[float],
    consistency_weight: float,
) -> torch.Tensor:
    output = {key: value.float() for key, value in output.items()}
    loss = criterion(output["logits"], targets)
    if not hierarchical:
        return loss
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
    return (
        loss
        + hierarchical_weight * (chd_loss + complexity_loss)
        + consistency_weight * consistency_loss
    )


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
    probabilities = np.asarray(probabilities, dtype=np.float64)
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
        "nll": float(-np.log(probabilities[np.arange(len(labels)), labels].clip(1e-12)).mean()),
        "wrong_mean_confidence": float(probabilities.max(1)[predictions != labels].mean()) if np.any(predictions != labels) else 0.0,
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
