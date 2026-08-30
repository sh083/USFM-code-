
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V15 balanced Simple-Complex resume protocol
- Base on latest debugged V12 only: checkpoints/heart_3class_v12_retrain_20260526_220223
- Add new EfficientNetV2-S models (multi-seed)
- Use equal-weight ensemble as primary result (leakage-safe)
- Optional appendix search on validation only (disabled by default)
"""

import os
import glob
import json
import time
import math
import random
import warnings
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    resnet50,
    convnext_base,
    efficientnet_v2_s,
)
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

warnings.filterwarnings("ignore")


# ============================================================================
# Utils
# ============================================================================

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def safe_load_state_dict(model: nn.Module, ckpt_path: str, map_location="cpu"):
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)
    return ckpt, missing, unexpected


# ============================================================================
# Attention blocks
# ============================================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.dim() == 4:
            b, c, _, _ = x.size()
            avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
            mx = F.adaptive_max_pool2d(x, 1).view(b, c)
            att = self.sigmoid(self.shared_mlp(avg) + self.shared_mlp(mx)).view(b, c, 1, 1)
            return x * att
        return x * self.sigmoid(self.shared_mlp(x))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.bn(self.conv(torch.cat([avg_out, max_out], dim=1))))


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


# ============================================================================
# Ultrasound augmentation
# ============================================================================

class SpeckleNoise:
    def __init__(self, std_range=(0.03, 0.08)):
        self.std_range = std_range

    def __call__(self, tensor):
        if random.random() < 0.5:
            std = random.uniform(*self.std_range)
            noise = torch.randn_like(tensor) * std
            tensor = torch.clamp(tensor + tensor * noise, 0.0, 1.0)
        return tensor


class GammaCorrection:
    def __init__(self, gamma_range=(0.8, 1.3)):
        self.gamma_range = gamma_range

    def __call__(self, tensor):
        if random.random() < 0.3:
            gamma = random.uniform(*self.gamma_range)
            tensor = torch.clamp(tensor, 1e-6, 1.0) ** gamma
        return tensor


# ============================================================================
# Models
# ============================================================================

class ResNet50Model(nn.Module):
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.3, 0.2), pretrained=True):
        super().__init__()
        self.backbone = resnet50(weights=None)
        if pretrained:
            # optional local pretrain; skip if not found
            if os.path.exists("resnet50-0676ba61.pth"):
                sd = torch.load("resnet50-0676ba61.pth", map_location="cpu")
                self.backbone.load_state_dict(sd, strict=False)
        self.num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.cbam3 = CBAM(1024, reduction=16, kernel_size=7)
        self.cbam4 = CBAM(2048, reduction=16, kernel_size=7)

        self.projection_head = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rates[0]),
            nn.Linear(self.num_features, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rates[1]),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(256, num_classes)
        )

    def forward_features(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.cbam3(x)
        x = self.backbone.layer4(x)
        x = self.cbam4(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, self.projection_head(features)
        return logits


class ConvNeXtModel(nn.Module):
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.3, 0.2), pretrained_local=True):
        super().__init__()
        self.backbone = convnext_base(weights=None)
        if pretrained_local and os.path.exists("convnext_base-6075fbad.pth"):
            sd = torch.load("convnext_base-6075fbad.pth", map_location="cpu")
            self.backbone.load_state_dict(sd, strict=False)

        self.num_features = 1024
        self.backbone.classifier = nn.Identity()

        # fixed: 512 after features[5], 1024 after features[7]
        self.cbam3 = CBAM(512, reduction=16, kernel_size=7)
        self.cbam4 = CBAM(1024, reduction=16, kernel_size=7)

        self.projection_head = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rates[0]),
            nn.Linear(self.num_features, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rates[1]),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(256, num_classes)
        )

    def forward_features(self, x):
        f = self.backbone.features
        x = f[0](x)
        x = f[1](x)
        x = f[2](x)
        x = f[3](x)
        x = f[4](x)
        x = f[5](x)
        x = self.cbam3(x)
        x = f[6](x)
        x = f[7](x)
        x = self.cbam4(x)
        x = self.backbone.avgpool(x)
        return x.flatten(1)

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, self.projection_head(features)
        return logits


class EfficientNetV2Model(nn.Module):
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.35, 0.2), pretrained_local=True):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        if pretrained_local and os.path.exists("efficientnet_v2_s-dd5fe13b.pth"):
            sd = torch.load("efficientnet_v2_s-dd5fe13b.pth", map_location="cpu")
            self.backbone.load_state_dict(sd, strict=False)

        self.num_features = 1280
        self.backbone.classifier = nn.Identity()

        self.cbam_final = CBAM(1280, reduction=16, kernel_size=7)

        self.projection_head = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 128)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rates[0]),
            nn.Linear(self.num_features, 512),
            nn.GELU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rates[1]),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rates[2]),
            nn.Linear(256, num_classes)
        )

    def forward_features(self, x):
        x = self.backbone.features(x)
        x = self.cbam_final(x)
        x = self.backbone.avgpool(x)
        return x.flatten(1)

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            return logits, self.projection_head(features)
        return logits


# ============================================================================
# Dataset / transforms
# ============================================================================

class HeartUltrasound3ClassDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        self.class_to_idx = {"normal717": 0, "simple718": 1, "complex702": 2}
        self._load_dataset()

    def _load_dataset(self):
        for class_name in ["normal717", "simple718", "complex702"]:
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            label = self.class_to_idx[class_name]
            for patient_folder in sorted(os.listdir(class_dir)):
                p_dir = os.path.join(class_dir, patient_folder)
                if not os.path.isdir(p_dir):
                    continue
                patient_id = f"{class_name}_{patient_folder}"
                for fname in sorted(os.listdir(p_dir)):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                        self.samples.append((os.path.join(p_dir, fname), label, patient_id))
                        self.labels.append(label)

        counts = Counter(self.labels)
        print(f"  ✓ 加载 {len(self.samples)} 个样本", flush=True)
        print(f"    Normal: {counts.get(0,0)}, Simple: {counts.get(1,0)}, Complex: {counts.get(2,0)}", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, patient_id = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, patient_id


def get_transforms(img_size=448, is_train=True, use_ultrasound_aug=False):
    if is_train:
        transform_list = [
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(degrees=12),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.04),
            transforms.ToTensor(),
        ]
        if use_ultrasound_aug:
            transform_list.extend([SpeckleNoise((0.02, 0.07)), GammaCorrection((0.85, 1.25))])
        transform_list.extend([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
        ])
        return transforms.Compose(transform_list)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_tta_transforms(img_size=448):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return [
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 24, img_size + 24)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 48, img_size + 48)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
    ]


class TTADataset(Dataset):
    def __init__(self, base_dataset, tta_transforms):
        self.base_dataset = base_dataset
        self.tta_transforms = tta_transforms

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img_path, label, patient_id = self.base_dataset.samples[idx]
        image = Image.open(img_path).convert("RGB")
        augmented = [t(image) for t in self.tta_transforms]
        return torch.stack(augmented), label, patient_id


# ============================================================================
# Loss / EMA / sched
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=1.7, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = label_smoothing

    def forward(self, inputs, targets):
        n_classes = inputs.size(1)
        with torch.no_grad():
            smooth_targets = torch.full_like(inputs, self.smoothing / (n_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        log_prob = F.log_softmax(inputs, dim=1)
        prob = torch.exp(log_prob)
        focal_weight = (1 - prob) ** self.gamma
        loss = -(focal_weight * smooth_targets * log_prob).sum(dim=1)
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


class SupConLossFixed(nn.Module):
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        device = features.device
        bs = features.shape[0]
        if bs < 4:
            return torch.zeros([], device=device, dtype=features.dtype)

        features = features.float()
        features = F.normalize(features, dim=1)

        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = 1.0 - torch.eye(bs, device=device)
        mask = mask * logits_mask

        if mask.sum() == 0:
            return torch.zeros([], device=device, dtype=features.dtype)

        exp_logits = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        pos_per_row = mask.sum(1)
        mean_log_prob = (mask * log_prob).sum(1) / torch.clamp(pos_per_row, min=1.0)

        valid_mask = (pos_per_row > 0).float()
        loss = -(self.temperature / self.base_temperature) * mean_log_prob
        loss = (loss * valid_mask).sum() / torch.clamp(valid_mask.sum(), min=1.0)
        return loss


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            assert name in self.shadow
            new_avg = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
            self.shadow[name] = new_avg.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            self.backup[name] = param.data.clone()
            param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


def mixup_data(x, y, alpha=0.3):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    _, _, h, w = x.shape
    r = np.sqrt(1 - lam)
    ch, cw = int(h * r), int(w * r)
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = np.clip(cy - ch // 2, 0, h), np.clip(cy + ch // 2, 0, h)
    x1, x2 = np.clip(cx - cw // 2, 0, w), np.clip(cx + cw // 2, 0, w)
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    return mixed, y, y[idx], lam


def mixed_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.current_epoch = 0
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            scale = self.current_epoch / max(self.warmup_epochs, 1)
            for i, pg in enumerate(self.optimizer.param_groups):
                pg["lr"] = self.base_lrs[i] * scale
        else:
            progress = (self.current_epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            for i, pg in enumerate(self.optimizer.param_groups):
                pg["lr"] = self.min_lr + (self.base_lrs[i] - self.min_lr) * cosine

    def get_lr(self):
        return self.optimizer.param_groups[-1]["lr"]


# ============================================================================
# Train / Eval
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    ema=None, use_augmix=True, mixup_alpha=0.3,
                    supcon_loss_fn=None, supcon_weight=0.15, scaler=None):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    n_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images, labels = batch[0].to(device), batch[1].to(device)
        if images.size(0) <= 1:
            continue

        optimizer.zero_grad(set_to_none=True)
        use_mix = False

        with torch.amp.autocast("cuda", enabled=(scaler is not None and device.type == "cuda")):
            if use_augmix and random.random() < 0.65:
                use_mix = True
                if random.random() < 0.5:
                    mixed, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
                else:
                    mixed, y_a, y_b, lam = cutmix_data(images, labels, alpha=1.0)
                logits = model(mixed)
                cls_loss = mixed_criterion(criterion, logits, y_a, y_b, lam)
                con_loss = torch.tensor(0.0, device=device)
            else:
                logits, feat = model(images, return_features=True)
                cls_loss = criterion(logits, labels)
                con_loss = supcon_loss_fn(feat, labels) if supcon_loss_fn is not None else torch.tensor(0.0, device=device)

            loss = cls_loss + supcon_weight * con_loss

        if scaler is not None and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if ema is not None:
            ema.update()

        running_loss += loss.item()
        n_batches += 1

        with torch.no_grad():
            if use_mix:
                preds = torch.argmax(model(images), dim=1)
            else:
                preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.detach().cpu().numpy().tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

        if (batch_idx + 1) % 100 == 0:
            print(f"    batch {batch_idx+1}/{len(dataloader)} loss={loss.item():.4f}", flush=True)

    n = max(n_batches, 1)
    if len(all_labels) == 0:
        return running_loss / n, 0.0
    return running_loss / n, accuracy_score(all_labels, all_preds)


def compute_metrics(all_labels, all_preds, all_probs, all_patient_ids=None):
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    per_class_recall = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    per_class_precision = cm.diagonal() / (cm.sum(axis=0) + 1e-8)

    specificities = []
    for c in range(3):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        specificities.append(tn / (tn + fp + 1e-8))

    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro")
        auc_per = [roc_auc_score((all_labels == c).astype(int), all_probs[:, c]) for c in range(3)]
    except Exception:
        auc = 0.0
        auc_per = [0.0, 0.0, 0.0]

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_macro": auc,
        "auc_per_class": auc_per,
        "confusion_matrix": cm,
        "per_class_recall": per_class_recall,
        "per_class_precision": per_class_precision,
        "specificities": np.array(specificities),
        "all_labels": all_labels,
        "all_preds": all_preds,
        "all_probs": all_probs,
        "all_patient_ids": all_patient_ids,
    }


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_probs, all_patient_ids = [], [], [], []

    for batch in dataloader:
        images, labels, patient_ids = batch[0].to(device), batch[1].to(device), batch[2]
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
        all_patient_ids.extend(list(patient_ids))

    return compute_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs), all_patient_ids)


@torch.no_grad()
def evaluate_model_tta(model, dataset, device, tta_transforms, batch_size=6, num_workers=4):
    model.eval()
    tta_dataset = TTADataset(dataset, tta_transforms)
    loader = DataLoader(tta_dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    all_labels, all_probs, all_patient_ids = [], [], []

    for batch in loader:
        aug_images, labels, patient_ids = batch
        # aug_images: (B, T, 3, H, W)
        b, t, c, h, w = aug_images.shape
        aug_images = aug_images.to(device).view(b * t, c, h, w)
        logits = model(aug_images)
        probs = F.softmax(logits, dim=1).view(b, t, -1).mean(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())
        all_patient_ids.extend(list(patient_ids))

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.argmax(all_probs, axis=1)
    return compute_metrics(all_labels, all_preds, all_probs, all_patient_ids)


@torch.no_grad()
def get_ensemble_probs_tta(models, dataset, device, tta_transforms, batch_size=6, num_workers=4, model_weights=None):
    all_model_probs = []
    model_labels, model_pids = None, None

    for i, model in enumerate(models):
        m = evaluate_model_tta(model, dataset, device, tta_transforms, batch_size=batch_size, num_workers=num_workers)
        all_model_probs.append(m["all_probs"])
        if model_labels is None:
            model_labels = np.array(m["all_labels"])
            model_pids = m["all_patient_ids"]

    all_model_probs = np.array(all_model_probs)  # (M, N, 3)

    if model_weights is None:
        ensemble_probs = np.mean(all_model_probs, axis=0)
    else:
        w = np.array(model_weights, dtype=np.float64)
        w = w / max(w.sum(), 1e-12)
        ensemble_probs = np.tensordot(w, all_model_probs, axes=(0, 0))

    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    return model_labels, ensemble_probs, ensemble_preds, model_pids, all_model_probs


# ============================================================================
# Patient-level
# ============================================================================

def patient_level_with_strategy(labels, probs, patient_ids, strategy="mean", class_bias=None,
                                top_k_ratio=0.33, confidence_power=2.0, softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {"labels": [], "probs": []})
    for label, prob, pid in zip(labels, probs, patient_ids):
        patient_data[pid]["labels"].append(int(label))
        patient_data[pid]["probs"].append(prob)

    patient_true, patient_pred, patient_probs_agg = [], [], []

    for _, data in patient_data.items():
        true_label = int(data["labels"][0])
        probs_array = np.array(data["probs"])
        n_frames = len(probs_array)

        if strategy == "mean":
            agg_probs = probs_array.mean(axis=0)
        elif strategy == "confidence_weighted":
            conf = np.max(probs_array, axis=1)
            w = conf ** confidence_power
            w = w / (w.sum() + 1e-12)
            agg_probs = np.sum(probs_array * w[:, None], axis=0)
        elif strategy == "top_k":
            k = max(1, int(np.ceil(n_frames * top_k_ratio)))
            conf = np.max(probs_array, axis=1)
            idx = np.argsort(conf)[-k:]
            agg_probs = probs_array[idx].mean(axis=0)
        else:
            agg_probs = probs_array.mean(axis=0)

        if class_bias is not None:
            agg_probs = agg_probs * np.array(class_bias)

        if softmax_temperature > 0 and strategy == "softmax_weighted":
            logits = np.log(np.clip(agg_probs, 1e-12, 1.0)) / softmax_temperature
            exp_logits = np.exp(logits - np.max(logits))
            agg_probs = exp_logits / exp_logits.sum()

        pred_label = int(np.argmax(agg_probs))
        patient_true.append(true_label)
        patient_pred.append(pred_label)
        patient_probs_agg.append(agg_probs)

    patient_true = np.array(patient_true)
    patient_pred = np.array(patient_pred)
    patient_probs_agg = np.array(patient_probs_agg)

    acc = accuracy_score(patient_true, patient_pred)
    _, _, f1, _ = precision_recall_fscore_support(patient_true, patient_pred, average="macro", zero_division=0)
    cm = confusion_matrix(patient_true, patient_pred, labels=[0, 1, 2])
    per_class_recall = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    per_class_precision = cm.diagonal() / (cm.sum(axis=0) + 1e-8)

    specificities = []
    for c in range(3):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        specificities.append(tn / (tn + fp + 1e-8))

    try:
        auc = roc_auc_score(patient_true, patient_probs_agg, multi_class="ovr", average="macro")
        auc_per = [roc_auc_score((patient_true == c).astype(int), patient_probs_agg[:, c]) for c in range(3)]
    except Exception:
        auc = 0.0
        auc_per = [0.0, 0.0, 0.0]

    return {
        "acc": float(acc),
        "f1": float(f1),
        "auc": float(auc),
        "per_class_recall": per_class_recall.tolist(),
        "per_class_precision": per_class_precision.tolist(),
        "specificities": [float(s) for s in specificities],
        "auc_per_class": [float(a) for a in auc_per],
        "confusion_matrix": cm.tolist(),
        "n_patients": len(patient_data),
    }


def search_best_strategy_val_only(labels, probs, patient_ids, log_fn):
    strategies = ["mean", "confidence_weighted", "top_k", "softmax_weighted"]
    biases = [
        None,
        [1.0, 1.1, 1.0], [1.0, 1.2, 1.0], [0.95, 1.2, 1.0],
        [1.0, 1.15, 0.95], [1.0, 1.2, 0.95], [0.95, 1.15, 0.95],
    ]
    topk = [0.2, 0.25, 0.33, 0.4]
    temps = [0.1, 0.2, 0.3]

    results = []
    for s in strategies:
        for b in biases:
            if s == "top_k":
                for r in topk:
                    pm = patient_level_with_strategy(labels, probs, patient_ids, strategy=s, class_bias=b, top_k_ratio=r)
                    results.append((pm["f1"], s, b, r, None, pm))
            elif s == "softmax_weighted":
                for t in temps:
                    pm = patient_level_with_strategy(labels, probs, patient_ids, strategy=s, class_bias=b, softmax_temperature=t)
                    results.append((pm["f1"], s, b, None, t, pm))
            else:
                pm = patient_level_with_strategy(labels, probs, patient_ids, strategy=s, class_bias=b)
                results.append((pm["f1"], s, b, None, None, pm))

    results.sort(key=lambda x: x[0], reverse=True)
    best = results[0]
    log_fn(f"  [Appendix] Val最佳策略: strategy={best[1]}, bias={best[2]}, top_k={best[3]}, temp={best[4]}, F1={best[0]:.4f}")
    return best


# ============================================================================
# Printing
# ============================================================================

def print_metrics(metrics, title, log_fn, class_names=None):
    if class_names is None:
        class_names = ["Normal", "Simple", "Complex"]

    log_fn("\n" + "=" * 80)
    log_fn(f"📊 {title}")
    log_fn("=" * 80)
    log_fn(f"  Accuracy:     {metrics['acc']:.4f} ({metrics['acc']*100:.2f}%)")
    log_fn(f"  Macro F1:     {metrics['f1']:.4f}")
    log_fn(f"  Macro AUC:    {metrics['auc_macro']:.4f}")

    log_fn("\n  📈 每类指标:")
    log_fn(f"  {'类别':<12} {'Recall':<14} {'Precision':<14} {'AUC':<10}")
    log_fn(f"  {'-'*50}")
    for i, name in enumerate(class_names):
        log_fn(f"  {name:<12} {metrics['per_class_recall'][i]:.4f} ({metrics['per_class_recall'][i]*100:.1f}%)  "
               f"{metrics['per_class_precision'][i]:.4f} ({metrics['per_class_precision'][i]*100:.1f}%)  "
               f"{metrics['auc_per_class'][i]:.4f}")


def print_patient_metrics(pm, title, log_fn, class_names=None):
    if class_names is None:
        class_names = ["Normal", "Simple", "Complex"]

    log_fn("\n" + "=" * 80)
    log_fn(f"📊 {title}")
    log_fn("=" * 80)
    log_fn(f"  病人数: {pm['n_patients']}")
    log_fn(f"  Accuracy: {pm['acc']:.4f} ({pm['acc']*100:.2f}%)")
    log_fn(f"  Macro F1:  {pm['f1']:.4f}")
    log_fn(f"  Macro AUC: {pm['auc']:.4f}")

    log_fn("\n  📈 每类指标:")
    log_fn(f"  {'类别':<12} {'Recall':<14} {'Precision':<14} {'AUC':<10}")
    log_fn(f"  {'-'*50}")
    for i, name in enumerate(class_names):
        log_fn(f"  {name:<12} {pm['per_class_recall'][i]:.4f} ({pm['per_class_recall'][i]*100:.1f}%)  "
               f"{pm['per_class_precision'][i]:.4f} ({pm['per_class_precision'][i]*100:.1f}%)  "
               f"{pm['auc_per_class'][i]:.4f}")


# ============================================================================
# Training routines
# ============================================================================

def build_optimizer_for_efficientnet(model, base_lr, weight_decay):
    backbone_params = list(model.backbone.features.parameters())
    head_params = list(model.cbam_final.parameters()) + list(model.projection_head.parameters()) + list(model.classifier.parameters())

    n_backbone = len(backbone_params)
    early_params = backbone_params[: n_backbone // 2]
    late_params = backbone_params[n_backbone // 2 :]

    early_ids = set(id(p) for p in early_params)
    late_ids = set(id(p) for p in late_params)
    head_params_clean = [p for p in head_params if id(p) not in early_ids and id(p) not in late_ids]

    optimizer = optim.AdamW([
        {"params": early_params, "lr": base_lr * 0.01},
        {"params": late_params, "lr": base_lr * 0.1},
        {"params": head_params_clean, "lr": base_lr},
    ], weight_decay=weight_decay)
    return optimizer



def object_state_dict_or_none(obj):
    return obj.state_dict() if obj is not None and hasattr(obj, "state_dict") else None


def load_object_state_if_possible(obj, state, log_fn, name):
    if obj is None or state is None:
        return False
    if not hasattr(obj, "load_state_dict"):
        return False
    try:
        obj.load_state_dict(state)
        log_fn(f"    Resume: loaded {name} state")
        return True
    except Exception as exc:
        log_fn(f"    Resume warning: could not load {name} state: {exc}")
        return False


def advance_scheduler_without_state(scheduler, n_steps, log_fn):
    if scheduler is None or n_steps <= 0:
        return
    try:
        for _ in range(int(n_steps)):
            scheduler.step()
        log_fn(f"    Resume: advanced scheduler by {int(n_steps)} epochs")
    except Exception as exc:
        log_fn(f"    Resume warning: could not advance scheduler: {exc}")


def resume_checkpoint_state(model, optimizer, scheduler, scaler, last_path, best_path,
                            device, config, log_fn):
    """Resume one newly trained model.

    Priority:
      1) *_last.pth: true checkpoint, includes optimizer/scaler/patience
      2) *_best.pth: warm resume, useful for old runs that did not save last
    """
    if not config.get("resume_effnet", False):
        return 0, -1.0, 0

    resume_path = None
    true_resume = False
    if os.path.exists(last_path):
        resume_path = last_path
        true_resume = True
    elif config.get("resume_allow_best", True) and os.path.exists(best_path):
        resume_path = best_path
        true_resume = False

    if resume_path is None:
        log_fn(f"    Resume: no checkpoint found for this model; start from epoch 1")
        return 0, -1.0, 0

    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    start_epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    best_score = float(ckpt.get("best_simple_score", ckpt.get("best_f1", -1.0))) if isinstance(ckpt, dict) else -1.0
    patience_counter = int(ckpt.get("patience_counter", 0)) if isinstance(ckpt, dict) and true_resume else 0

    if true_resume:
        load_object_state_if_possible(optimizer, ckpt.get("optimizer_state_dict"), log_fn, "optimizer")
        scheduler_loaded = load_object_state_if_possible(scheduler, ckpt.get("scheduler_state_dict"), log_fn, "scheduler")
        load_object_state_if_possible(scaler, ckpt.get("scaler_state_dict"), log_fn, "scaler")
        if not scheduler_loaded:
            advance_scheduler_without_state(scheduler, start_epoch, log_fn)
        log_fn(f"    ✅ True resume from {resume_path}: next epoch={start_epoch + 1}, best_score={best_score:.4f}, patience={patience_counter}")
    else:
        # Older best checkpoints do not contain optimizer state. Continue from
        # the best weights and approximate LR position by advancing scheduler.
        advance_scheduler_without_state(scheduler, start_epoch, log_fn)
        patience_counter = 0
        log_fn(f"    ⚠️ Warm resume from best checkpoint {resume_path}: next epoch={start_epoch + 1}, optimizer reset")

    return start_epoch, best_score, patience_counter


def save_last_checkpoint(path, epoch, model, optimizer, scheduler, scaler, config,
                         best_score, best_macro_f1, best_simple_recall, patience_counter):
    payload = {
        "epoch": int(epoch),
        "best_f1": float(best_macro_f1),
        "best_simple_score": float(best_score),
        "best_simple_recall": float(best_simple_recall),
        "patience_counter": int(patience_counter),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": object_state_dict_or_none(optimizer),
        "scheduler_state_dict": object_state_dict_or_none(scheduler),
        "scaler_state_dict": object_state_dict_or_none(scaler),
        "config": config,
    }
    torch.save(payload, path)


def train_efficientnet(model, train_loader, val_loader, config, device,
                       log_fn, model_name="effv2s", save_dir="checkpoints"):
    class_weights = torch.tensor(config["class_weights"], device=device)
    criterion = FocalLoss(alpha=class_weights, gamma=config["focal_gamma"], label_smoothing=config["label_smoothing"])
    supcon_fn = SupConLossFixed(temperature=config["supcon_temperature"]) if config["use_supcon"] else None
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    optimizer = build_optimizer_for_efficientnet(model, config["base_lr"], config["weight_decay"])
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=config["warmup_epochs"], total_epochs=config["num_epochs"], min_lr=1e-7)
    ema = EMA(model, decay=config["ema_decay"])

    best_val_f1 = -1.0
    best_macro_f1 = -1.0
    best_simple_recall = -1.0
    patience_counter = 0
    best_path = os.path.join(save_dir, f"{model_name}_best.pth")
    last_path = os.path.join(save_dir, f"{model_name}_last.pth")

    start_epoch, resume_best_score, patience_counter = resume_checkpoint_state(
        model, optimizer, scheduler, scaler, last_path, best_path, device, config, log_fn
    )
    if resume_best_score >= 0:
        best_val_f1 = resume_best_score
        if os.path.exists(best_path):
            try:
                best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
                best_macro_f1 = float(best_ckpt.get("best_f1", -1.0))
                best_simple_recall = float(best_ckpt.get("best_simple_recall", -1.0))
            except Exception:
                best_macro_f1 = -1.0
                best_simple_recall = -1.0

    for epoch in range(start_epoch, config["num_epochs"]):
        scheduler.step()
        lr_now = scheduler.get_lr()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            ema=ema, use_augmix=config["use_augmix"], mixup_alpha=config["mixup_alpha"],
            supcon_loss_fn=supcon_fn, supcon_weight=config["supcon_weight"], scaler=scaler
        )

        if ema is not None:
            ema.apply_shadow()
        val_m = evaluate_model(model, val_loader, device)
        if ema is not None:
            ema.restore()

        log_fn(f"\n  [{model_name}] Epoch {epoch+1}/{config['num_epochs']} (lr={lr_now:.2e})")
        log_fn(f"    训练 Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        log_fn(f"    验证 F1={val_m['f1']:.4f}, Acc={val_m['acc']:.4f}, AUC={val_m['auc_macro']:.4f}")
        log_fn(f"    Recall: N={val_m['per_class_recall'][0]:.3f}, S={val_m['per_class_recall'][1]:.3f}, C={val_m['per_class_recall'][2]:.3f}")

        val_score = simple_recall_priority_score(
            val_m,
            beta=config.get("simple_metric_beta", 1.0),
            min_simple_recall=config.get("simple_min_recall", 0.70),
            min_complex_recall=config.get("complex_min_recall", 0.78),
            alpha=config.get("balanced_select_alpha", 0.08),
            simple_penalty=config.get("simple_penalty", 0.60),
            complex_penalty=config.get("complex_penalty", 0.85),
        )
        log_fn(f"    Simple-aware score={val_score:.4f}")

        if val_score > best_val_f1:
            best_val_f1 = val_score
            best_macro_f1 = float(val_m["f1"])
            best_simple_recall = float(val_m["per_class_recall"][1])
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "best_f1": float(val_m["f1"]),
                "best_simple_score": float(best_val_f1),
                "best_simple_recall": float(val_m["per_class_recall"][1]),
                "model_state_dict": model.state_dict(),
                "config": config,
            }, best_path)
        else:
            patience_counter += 1

        save_last_checkpoint(
            last_path,
            epoch + 1,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            best_val_f1,
            best_macro_f1 if best_macro_f1 >= 0 else float(val_m["f1"]),
            best_simple_recall if best_simple_recall >= 0 else float(val_m["per_class_recall"][1]),
            patience_counter,
        )
        log_fn(f"    Last checkpoint saved: {last_path}")

        if patience_counter >= config["early_stopping_patience"]:
            log_fn(f"    🛑 Early stopping at epoch {epoch+1}")
            break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    log_fn(f"  ✓ [{model_name}] 最佳模型: Epoch {ckpt['epoch']}, F1={ckpt['best_f1']:.4f}, SimpleScore={ckpt.get('best_simple_score', ckpt['best_f1']):.4f}, S_recall={ckpt.get('best_simple_recall', -1):.3f}")
    return model, float(ckpt["best_f1"])



def simple_recall_priority_score(metrics, beta=1.0, min_simple_recall=0.70,
                                 min_complex_recall=0.78, alpha=0.08,
                                 simple_penalty=0.60, complex_penalty=0.85):
    """Balanced validation score for checkpoint/model selection.

    V14 proved that Simple recall can be raised, but Complex recall collapsed.
    V15 therefore treats Simple and Complex as dual constraints instead of
    optimizing Simple alone.
    """
    macro_f1 = float(metrics.get("f1", 0.0))
    recalls = metrics.get("per_class_recall", [0.0, 0.0, 0.0])
    simple_recall = float(recalls[1])
    complex_recall = float(recalls[2])
    simple_gap = max(0.0, float(min_simple_recall) - simple_recall)
    complex_gap = max(0.0, float(min_complex_recall) - complex_recall)
    return (
        macro_f1
        + float(alpha) * simple_recall
        + float(alpha) * complex_recall
        - float(simple_penalty) * simple_gap
        - float(complex_penalty) * complex_gap
    )


def normalize_probs(probs):
    probs = np.asarray(probs, dtype=np.float64)
    denom = probs.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return probs / denom


def apply_simple_bias_to_probs(probs, bias):
    """Add a validation-selected probability bias to Simple and renormalize."""
    out = np.asarray(probs, dtype=np.float64).copy()
    out[:, 1] = np.clip(out[:, 1] + float(bias), 1e-8, 1.0)
    return normalize_probs(out)


def patient_probs_mean(labels, probs, patient_ids):
    patient_dict = defaultdict(lambda: {"labels": [], "probs": []})
    for y, p, pid in zip(labels, probs, patient_ids):
        patient_dict[str(pid)]["labels"].append(int(y))
        patient_dict[str(pid)]["probs"].append(np.asarray(p, dtype=np.float64))

    pids, y_true, p_probs = [], [], []
    for pid, item in patient_dict.items():
        pids.append(pid)
        y_true.append(Counter(item["labels"]).most_common(1)[0][0])
        p_probs.append(np.mean(np.stack(item["probs"], axis=0), axis=0))
    return pids, np.asarray(y_true), normalize_probs(np.asarray(p_probs))


def compute_patient_metrics_from_probs(labels, probs, patient_ids):
    pids, y_true, p_probs = patient_probs_mean(labels, probs, patient_ids)
    y_pred = np.argmax(p_probs, axis=1)
    m = compute_metrics(y_true, y_pred, p_probs, pids)
    m["patient_ids_unique"] = pids
    m["patient_labels"] = y_true
    m["patient_probs"] = p_probs
    m["patient_preds"] = y_pred
    return m


def search_simple_bias_on_validation(labels, probs, patient_ids, bias_grid,
                                     min_simple_recall=0.70, min_complex_recall=0.78,
                                     log_fn=print):
    """Choose a conservative Simple bias using validation set only."""
    best = None
    rows = []
    for bias in bias_grid:
        biased = apply_simple_bias_to_probs(probs, bias)
        m = compute_patient_metrics_from_probs(labels, biased, patient_ids)
        simple_recall = float(m["per_class_recall"][1])
        complex_recall = float(m["per_class_recall"][2])
        macro_f1 = float(m["f1"])
        simple_gap = max(0.0, float(min_simple_recall) - simple_recall)
        complex_gap = max(0.0, float(min_complex_recall) - complex_recall)
        score = macro_f1 - 0.45 * simple_gap - 0.75 * complex_gap
        rows.append((score, bias, macro_f1, simple_recall, complex_recall, m))
        log_fn(f"    Simple bias={bias:+.3f}: PatF1={macro_f1:.4f}, S_recall={simple_recall:.3f}, C_recall={complex_recall:.3f}, score={score:.4f}")
        if best is None or score > best[0]:
            best = rows[-1]
    return best


def validation_weighted_topk_ensemble(all_val_probs, val_labels, val_pids, top_k=4, temperature=0.12,
                                      min_simple_recall=0.70, min_complex_recall=0.78,
                                      model_names=None, force_convnext=True, convnext_min_weight=0.35,
                                      alpha=0.08, simple_penalty=0.60, complex_penalty=0.85,
                                      log_fn=print):
    scores = []
    metrics_list = []
    for i, probs in enumerate(all_val_probs):
        m = compute_patient_metrics_from_probs(val_labels, probs, val_pids)
        score = simple_recall_priority_score(
            m,
            min_simple_recall=min_simple_recall,
            min_complex_recall=min_complex_recall,
            alpha=alpha,
            simple_penalty=simple_penalty,
            complex_penalty=complex_penalty,
        )
        scores.append(score)
        metrics_list.append(m)
        name = model_names[i] if model_names is not None and i < len(model_names) else f"模型{i+1}"
        log_fn(f"    Val模型{i+1}({name}): PatF1={m['f1']:.4f}, S={m['per_class_recall'][1]:.3f}, C={m['per_class_recall'][2]:.3f}, score={score:.4f}")

    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)[::-1].tolist()
    k = max(1, min(int(top_k), len(order)))
    selected = order[:k]

    conv_idx = None
    if model_names is not None:
        for i, name in enumerate(model_names):
            if "convnext" in str(name).lower():
                conv_idx = i
                break
    if force_convnext and conv_idx is not None and conv_idx not in selected:
        selected = selected[: max(0, k - 1)] + [conv_idx]
        # Keep selected order deterministic and score-aware.
        selected = sorted(set(selected), key=lambda idx: scores[idx], reverse=True)

    selected_scores = scores[selected]
    temp = max(float(temperature), 1e-6)
    raw = np.exp((selected_scores - selected_scores.max()) / temp)
    selected_weights = raw / raw.sum()
    full_weights = np.zeros(len(scores), dtype=np.float64)
    for idx, w in zip(selected, selected_weights):
        full_weights[idx] = w

    if force_convnext and conv_idx is not None and conv_idx in selected:
        min_w = float(convnext_min_weight)
        if full_weights[conv_idx] < min_w and len(selected) > 1:
            remaining = 1.0 - min_w
            other_sum = full_weights.sum() - full_weights[conv_idx]
            for idx in selected:
                if idx == conv_idx:
                    full_weights[idx] = min_w
                else:
                    full_weights[idx] = full_weights[idx] / max(other_sum, 1e-12) * remaining

    log_fn(f"    选择Top-{len(selected)}模型: " + ", ".join([f'#{idx+1}(w={full_weights[idx]:.3f})' for idx in selected]))
    return full_weights.tolist(), selected, scores.tolist()


def weighted_average_model_probs(all_model_probs, model_weights):
    weights = np.asarray(model_weights, dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in all_model_probs], axis=0)
    return np.tensordot(weights, stacked, axes=(0, 0))


def export_error_csv(save_dir, prefix, labels, probs, patient_ids, class_names=None):
    if class_names is None:
        class_names = ["Normal", "Simple", "Complex"]
    import csv

    probs = normalize_probs(probs)
    preds = np.argmax(probs, axis=1)
    path = os.path.join(save_dir, f"{prefix}_errors.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "true", "pred", "p_normal", "p_simple", "p_complex",
                    "is_simple_case", "simple_missed"])
        for y, pred, p, pid in zip(labels, preds, probs, patient_ids):
            y = int(y)
            pred = int(pred)
            if y != pred or y == 1:
                w.writerow([
                    pid, class_names[y], class_names[pred],
                    float(p[0]), float(p[1]), float(p[2]),
                    int(y == 1), int(y == 1 and pred != 1),
                ])
    return path


# ============================================================================
# V12 loader (latest directory only)
# ============================================================================

def load_latest_v12_models_only(device, v12_dir, log_fn):
    if not os.path.isdir(v12_dir):
        raise FileNotFoundError(f"V12目录不存在: {v12_dir}")

    loaded_models = []
    model_infos = []

    candidate_files = [
        ("resnet50_seed42_best.pth", "ResNet50(seed42)"),
        ("resnet50_seed123_best.pth", "ResNet50(seed123)"),
        ("resnet50_seed2026_best.pth", "ResNet50(seed2026)"),
        ("convnext_base_best.pth", "ConvNeXt-Base"),
    ]

    for fname, mname in candidate_files:
        path = os.path.join(v12_dir, fname)
        if not os.path.exists(path):
            log_fn(f"  ⚠️ 缺失: {path}")
            continue

        if "convnext" in fname:
            model = ConvNeXtModel(num_classes=3, pretrained_local=True).to(device)
        else:
            model = ResNet50Model(num_classes=3, pretrained=True).to(device)

        ckpt, missing, unexpected = safe_load_state_dict(model, path, map_location=device)
        model.eval()

        best_f1 = float(ckpt.get("best_f1", -1.0)) if isinstance(ckpt, dict) else -1.0
        log_fn(f"  ✅ 加载 {mname}: {fname} (best_f1={best_f1:.4f}, missing={len(missing)}, unexpected={len(unexpected)})")
        loaded_models.append(model)
        model_infos.append(mname)

    if len(loaded_models) == 0:
        raise RuntimeError("未加载到任何V12模型，请检查目录下 .pth 文件")

    return loaded_models, model_infos


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="datasets/heart_split 2")
    parser.add_argument("--v12_dir", type=str, default="checkpoints/heart_3class_v12_retrain_20260526_220223")
    parser.add_argument("--img_size", type=int, default=448)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--base_lr", type=float, default=3e-5)
    parser.add_argument("--num_epochs", type=int, default=120)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--weight_decay", type=float, default=0.03)
    parser.add_argument("--early_stopping_patience", type=int, default=24)
    parser.add_argument("--class_weights", type=str, default="1.0,1.50,1.40")
    parser.add_argument("--focal_gamma", type=float, default=1.3)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--supcon_weight", type=float, default=0.10)
    parser.add_argument("--supcon_temperature", type=float, default=0.07)
    parser.add_argument("--mixup_alpha", type=float, default=0.15)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--effnet_seeds", type=str, default="42,123,2026")
    parser.add_argument("--use_ultrasound_aug", action="store_true", default=True)
    parser.add_argument("--run_appendix_val_search", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--simple_metric_beta", type=float, default=1.0,
                        help="Validation checkpoint score weights Simple recall; higher values favor recall.")
    parser.add_argument("--simple_min_recall", type=float, default=0.70,
                        help="Target Simple recall used by validation-only calibration.")
    parser.add_argument("--top_k_models", type=int, default=4,
                        help="Use top-K validation models for the primary weighted ensemble.")
    parser.add_argument("--ensemble_temperature", type=float, default=0.12,
                        help="Softmax temperature converting validation scores into ensemble weights.")
    parser.add_argument("--simple_bias_grid", type=str, default="-0.05,-0.025,0.0,0.025,0.05",
                        help="Validation-only logit/probability bias grid for Simple CHD calibration.")
    parser.add_argument("--export_hard_cases", action="store_true", default=True,
                        help="Export frame- and patient-level error CSVs for Simple CHD review.")




    parser.add_argument("--complex_min_recall", type=float, default=0.78,
                        help="Target Complex recall used by balanced model selection/calibration.")
    parser.add_argument("--force_convnext", action="store_true", default=True,
                        help="Force ConvNeXt-Base into the final ensemble when available.")
    parser.add_argument("--convnext_min_weight", type=float, default=0.35,
                        help="Minimum final ensemble weight assigned to ConvNeXt-Base when forced.")
    parser.add_argument("--balanced_select_alpha", type=float, default=0.08,
                        help="Small reward for Simple and Complex recall in model selection.")
    parser.add_argument("--simple_penalty", type=float, default=0.60,
                        help="Penalty strength when validation Simple recall is below target.")
    parser.add_argument("--complex_penalty", type=float, default=0.85,
                        help="Penalty strength when validation Complex recall is below target.")


    parser.add_argument("--resume_dir", type=str, default="",
                        help="Existing checkpoint directory to resume. If set, save_dir uses this directory.")
    parser.add_argument("--resume_effnet", action="store_true", default=False,
                        help="Resume newly trained EfficientNet models from *_last.pth in resume_dir/save_dir.")
    parser.add_argument("--resume_allow_best", action="store_true", default=True,
                        help="If *_last.pth is absent, warm-resume from *_best.pth when available.")


    args = parser.parse_args()

    seed_everything(args.seed)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    config = {
        "data_dir": args.data_dir,
        "img_size": args.img_size,
        "num_workers": args.num_workers,
        "batch_size": args.batch_size,
        "base_lr": args.base_lr,
        "warmup_epochs": args.warmup_epochs,
        "num_epochs": args.num_epochs,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "focal_gamma": args.focal_gamma,
        "class_weights": [float(x) for x in args.class_weights.split(",")],
        "use_supcon": True,
        "supcon_weight": args.supcon_weight,
        "supcon_temperature": args.supcon_temperature,
        "use_augmix": True,
        "mixup_alpha": args.mixup_alpha,
        "ema_decay": args.ema_decay,
        "early_stopping_patience": args.early_stopping_patience,
        "use_tta": True,
        "use_ultrasound_aug": bool(args.use_ultrasound_aug),
        "effnet_seeds": [int(x) for x in args.effnet_seeds.split(",") if x.strip() != ""],

        "simple_metric_beta": args.simple_metric_beta,
        "simple_min_recall": args.simple_min_recall,
        "top_k_models": args.top_k_models,
        "ensemble_temperature": args.ensemble_temperature,
        "simple_bias_grid": [float(x) for x in args.simple_bias_grid.split(",") if x.strip() != ""],
        "export_hard_cases": bool(args.export_hard_cases),



        "complex_min_recall": args.complex_min_recall,
        "force_convnext": bool(args.force_convnext),
        "convnext_min_weight": args.convnext_min_weight,
        "balanced_select_alpha": args.balanced_select_alpha,
        "simple_penalty": args.simple_penalty,
        "complex_penalty": args.complex_penalty,

        "resume_dir": args.resume_dir,
        "resume_effnet": bool(args.resume_effnet or args.resume_dir),
        "resume_allow_best": bool(args.resume_allow_best),

        "v12_dir": args.v12_dir,
    }

    if args.resume_dir:
        save_dir = args.resume_dir
        os.makedirs(save_dir, exist_ok=True)
        log_file = os.path.join(save_dir, f"train_log_3class_v15_balanced_sc_resume_{timestamp}.log")
        root_log_file = f"train_log_3class_v15_balanced_sc_resume_{timestamp}.log"
    else:
        save_dir = f"checkpoints/heart_3class_v15_balanced_sc_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        log_file = os.path.join(save_dir, f"train_log_3class_v15_balanced_sc_{timestamp}.log")
        root_log_file = f"train_log_3class_v15_balanced_sc_{timestamp}.log"

    def log_print(msg):
        print(msg, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
        with open(root_log_file, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_print("=" * 90)
    log_print("🏆 三分类 V15-BALANCED-SC-RESUME — Top-K加权集成 + Simple校准 + 断点续训")
    log_print("=" * 90)
    log_print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_print(f"设备: {device}")
    if device.type == "cuda":
        log_print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        log_print(f"显存: {mem:.1f} GB")
    log_print("")
    log_print("策略说明:")
    log_print("  1) 只复用 debug 后最新 V12 权重 (20260526 retrain)")
    log_print("  2) 新训练 EfficientNetV2-S (多seed)")
    log_print("  3) 主结果使用验证集Top-K加权集成 + Simple校准 + patient mean")
    log_print("  4) 每个新训练EffNet模型保存 *_last.pth，支持 --resume_dir 续训")
    log_print("  5) Oracle / 策略网格仅作为附录，默认关闭")
    log_print("=" * 90)

    # data
    log_print("\n📂 加载数据...")
    train_transform = get_transforms(config["img_size"], is_train=True, use_ultrasound_aug=config["use_ultrasound_aug"])
    val_transform = get_transforms(config["img_size"], is_train=False)

    log_print("  训练集:")
    train_dataset = HeartUltrasound3ClassDataset(os.path.join(config["data_dir"], "train"), transform=train_transform)
    log_print("  验证集:")
    val_dataset = HeartUltrasound3ClassDataset(os.path.join(config["data_dir"], "val"), transform=val_transform)
    log_print("  测试集:")
    test_dataset = HeartUltrasound3ClassDataset(os.path.join(config["data_dir"], "test"), transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False,
                            num_workers=config["num_workers"], pin_memory=True)

    tta_transforms = get_tta_transforms(config["img_size"])

    all_models = []
    all_model_names = []

    # Phase A: latest V12 only
    log_print("\n" + "🔵" * 40)
    log_print("Phase A: 仅加载最新 V12 Debug 后权重")
    log_print("🔵" * 40)
    v12_models, v12_infos = load_latest_v12_models_only(device, config["v12_dir"], log_print)
    all_models.extend(v12_models)
    all_model_names.extend(v12_infos)

    # Phase B: train efficientnet
    log_print("\n" + "🟢" * 40)
    log_print("Phase B: 训练 EfficientNetV2-S")
    log_print("🟢" * 40)

    for i, seed in enumerate(config["effnet_seeds"]):
        seed_everything(seed)
        log_print("\n" + "=" * 60)
        log_print(f"  EfficientNetV2-S 模型 {i+1}/{len(config['effnet_seeds'])} (seed={seed})")
        log_print("=" * 60)

        model = EfficientNetV2Model(num_classes=3, pretrained_local=True).to(device)
        model_name = f"effv2s_seed{seed}"
        model, best_f1 = train_efficientnet(model, train_loader, val_loader, config, device,
                                            log_print, model_name=model_name, save_dir=save_dir)
        all_models.append(model)
        all_model_names.append(f"EffNetV2-S(seed={seed})")
        log_print(f"  ✅ EfficientNetV2-S (seed={seed}) 完成: Val F1={best_f1:.4f}")

    # Phase C: ensemble
    log_print("\n" + "🏆" * 40)
    log_print("Phase C: 集成评估 (主结果=等权+mean)")
    log_print("🏆" * 40)

    n_models = len(all_models)
    log_print(f"\n  集成模型数: {n_models}")
    for i, name in enumerate(all_model_names):
        log_print(f"    模型{i+1}: {name}")

    # single model
    single_results = []
    for i, model in enumerate(all_models):
        m = evaluate_model_tta(model, test_dataset, device, tta_transforms, batch_size=6, num_workers=config["num_workers"])
        pm = patient_level_with_strategy(m["all_labels"], m["all_probs"], m["all_patient_ids"], strategy="mean")
        single_results.append({"frame": m, "patient": pm})
        log_print(f"  模型{i+1} 病人级(mean): F1={pm['f1']:.4f}, N={pm['per_class_recall'][0]:.3f}, S={pm['per_class_recall'][1]:.3f}, C={pm['per_class_recall'][2]:.3f}")

    # V15 primary: balanced validation-weighted Top-K ensemble + conservative Simple calibration
    log_print(f"\n  --- V15 验证集选择 Balanced Top-K 加权集成 ---")
    v_labels, v_probs_equal, _, v_pids, val_model_probs = get_ensemble_probs_tta(
        all_models, val_dataset, device, tta_transforms, batch_size=6,
        num_workers=config["num_workers"], model_weights=None
    )
    model_weights, selected_models, val_model_scores = validation_weighted_topk_ensemble(
        val_model_probs, v_labels, v_pids,
        top_k=config["top_k_models"],
        temperature=config["ensemble_temperature"],
        min_simple_recall=config["simple_min_recall"],
        min_complex_recall=config["complex_min_recall"],
        model_names=all_model_names,
        force_convnext=config["force_convnext"],
        convnext_min_weight=config["convnext_min_weight"],
        alpha=config["balanced_select_alpha"],
        simple_penalty=config["simple_penalty"],
        complex_penalty=config["complex_penalty"],
        log_fn=log_print,
    )

    ens_labels, _, _, ens_pids, test_model_probs = get_ensemble_probs_tta(
        all_models, test_dataset, device, tta_transforms, batch_size=6,
        num_workers=config["num_workers"], model_weights=None
    )
    ens_probs = weighted_average_model_probs(test_model_probs, model_weights)
    ens_preds = np.argmax(ens_probs, axis=1)
    ens_metrics = compute_metrics(ens_labels, ens_preds, ens_probs, ens_pids)
    print_metrics(ens_metrics, f"V15 Balanced Top-K加权集成 TTA 帧级结果", log_print)

    # Choose Simple bias on validation only, then apply once to test.
    v_weighted_probs = weighted_average_model_probs(val_model_probs, model_weights)
    log_print("\n  --- 验证集 Simple bias 校准搜索 ---")
    best_bias = search_simple_bias_on_validation(
        v_labels, v_weighted_probs, v_pids,
        bias_grid=config["simple_bias_grid"],
        min_simple_recall=config["simple_min_recall"],
        min_complex_recall=config["complex_min_recall"],
        log_fn=log_print,
    )
    _, simple_bias, val_f1_b, val_s_b, val_c_b, _ = best_bias
    log_print(f"  选择 Simple bias={simple_bias:+.2f} (Val PatF1={val_f1_b:.4f}, S={val_s_b:.3f}, C={val_c_b:.3f})")

    pm_uncal = patient_level_with_strategy(ens_labels, ens_probs, ens_pids, strategy="mean")
    print_patient_metrics(pm_uncal, "V15 Balanced Top-K加权集成 病人级(mean, 未校准)", log_print)

    final_probs = apply_simple_bias_to_probs(ens_probs, simple_bias)
    final_pm = compute_patient_metrics_from_probs(ens_labels, final_probs, ens_pids)
    print_patient_metrics(final_pm, "V15 Balanced Top-K加权集成 病人级(mean + Simple校准, 主结果)", log_print)

    if config.get("export_hard_cases", True):
        frame_csv = export_error_csv(save_dir, "frame_level_v15", ens_labels, final_probs, ens_pids)
        pids_u, y_u, p_u = patient_probs_mean(ens_labels, final_probs, ens_pids)
        patient_csv = export_error_csv(save_dir, "patient_level_v15", y_u, p_u, pids_u)
        log_print(f"  Hard cases CSV: {frame_csv}")
        log_print(f"  Patient hard cases CSV: {patient_csv}")

    # optional appendix: val-only strategy search
    appendix_strategy = None
    if args.run_appendix_val_search:
        log_print("\n  --- 附录: 验证集策略搜索 (不用于主结果) ---")
        v_labels, v_probs, _, v_pids, _ = get_ensemble_probs_tta(
            all_models, val_dataset, device, tta_transforms, batch_size=6, num_workers=config["num_workers"], model_weights=None
        )
        best = search_best_strategy_val_only(v_labels, v_probs, v_pids, log_print)
        _, s, b, r, t, _ = best
        appendix_strategy = {"strategy": s, "bias": b, "top_k_ratio": r, "temperature": t}

        kwargs = {"strategy": s, "class_bias": b}
        if r is not None:
            kwargs["top_k_ratio"] = r
        if t is not None:
            kwargs["softmax_temperature"] = t
        pm_valpick = patient_level_with_strategy(ens_labels, ens_probs, ens_pids, **kwargs)
        print_patient_metrics(pm_valpick, "附录结果: 验证集选策略应用到测试集", log_print)

    # summary
    log_print("\n" + "🏁" * 40)
    log_print("V15-BALANCED-SC-RESUME 最终总结")
    log_print("🏁" * 40)
    log_print(f"  主结果(TopK加权+Simple校准+patient mean): PatF1={final_pm['f1']:.4f}, PatAcc={final_pm['acc']*100:.2f}%")
    log_print(f"  分类Recall: N={final_pm['per_class_recall'][0]*100:.1f}%  S={final_pm['per_class_recall'][1]*100:.1f}%  C={final_pm['per_class_recall'][2]*100:.1f}%")
    log_print(f"  Resume目录: {save_dir}")

    final_results = {
        "version": "v15_balanced_sc",
        "timestamp": timestamp,
        "v12_source_dir": config["v12_dir"],
        "resume_dir": config.get("resume_dir", ""),
        "resume_effnet": bool(config.get("resume_effnet", False)),
        "n_models": n_models,
        "model_names": all_model_names,
        "ensemble_primary": "validation_topk_weighted + simple_bias_calibration + patient_mean",
        "model_weights": model_weights,
        "selected_models": selected_models,
        "val_model_scores": val_model_scores,
        "simple_bias": float(simple_bias),
        "complex_min_recall": float(config["complex_min_recall"]),
        "force_convnext": bool(config["force_convnext"]),
        "convnext_min_weight": float(config["convnext_min_weight"]),
        "ensemble_frame_f1": float(ens_metrics["f1"]),
        "ensemble_frame_auc": float(ens_metrics["auc_macro"]),
        "ensemble_patient_f1": float(final_pm["f1"]),
        "ensemble_patient_acc": float(final_pm["acc"]),
        "ensemble_patient_recall": final_pm["per_class_recall"],
        "appendix_val_strategy": appendix_strategy,
        "single_models": [
            {
                "name": all_model_names[i],
                "patient_f1": float(single_results[i]["patient"]["f1"]),
                "patient_recall": single_results[i]["patient"]["per_class_recall"],
            }
            for i in range(len(single_results))
        ],
    }

    with open(os.path.join(save_dir, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)

    np.savez(
        os.path.join(save_dir, "test_predictions.npz"),
        true_labels=ens_labels,
        ensemble_probs=final_probs,
        patient_ids=np.array(ens_pids, dtype=object),
    )

    log_print("\n" + "=" * 90)
    log_print("✅ V15-BALANCED-SC-RESUME 实验完成")
    log_print(f"输出目录: {save_dir}")
    log_print("=" * 90)


if __name__ == "__main__":
    main()
