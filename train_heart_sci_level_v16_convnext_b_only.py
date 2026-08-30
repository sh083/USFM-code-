#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# filepath: /home/data/t180639/mydirectory/USFM-master/train_heart_sci_level.py
"""
============================================================================
三分类 V16-CONVNEXT-B-ONLY — 固定700例split多seed重训 + ConvNeXt-B-only ensemble
============================================================================
目的:
  1. 使用同一个 700例固定 split: datasets/heart_split 2
  2. 从 ImageNet 预训练 ConvNeXt-B 开始，训练 5 个不同 seed
  3. 不加载任何 202603/202604/202605 历史 checkpoint
  4. 只用验证集选择 ensemble 权重、ensemble 类型和 patient-level 策略
  5. 测试集只做一次最终评估，禁用 test oracle

输出:
  - convnext_b_seed*_best.pth
  - training_history.csv
  - 每个 seed 的 loss/accuracy/F1/AUC 曲线 PNG/PDF
  - test_results.json
  - test_predictions.npz / val_predictions.npz
  - val_selected_strategy.json
============================================================================
"""

import os
import sys
import copy
import csv
import json
import time
import random
import warnings
import glob
import argparse
from collections import OrderedDict, Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


# ============================================================================
# 第一部分: 注意力模块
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
            avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
            max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
            w = self.sigmoid(self.shared_mlp(avg_pool) + self.shared_mlp(max_pool))
            return x * w.view(b, c, 1, 1)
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
# 第二部分: 超声专用增强
# ============================================================================

class SpeckleNoise:
    """模拟超声斑点噪声"""
    def __init__(self, std_range=(0.03, 0.08)):
        self.std_range = std_range

    def __call__(self, tensor):
        if random.random() < 0.5:  # 50% 概率应用
            std = random.uniform(*self.std_range)
            noise = torch.randn_like(tensor) * std
            return torch.clamp(tensor * (1 + noise), 0.0, 1.0)
        return tensor


class GammaCorrection:
    """模拟超声增益变化"""
    def __init__(self, gamma_range=(0.8, 1.3)):
        self.gamma_range = gamma_range

    def __call__(self, tensor):
        if random.random() < 0.3:  # 30% 概率应用
            gamma = random.uniform(*self.gamma_range)
            return torch.clamp(tensor.pow(gamma), 0.0, 1.0)
        return tensor


# ============================================================================
# 第三部分: 模型定义
# ============================================================================

class ResNet50Model(nn.Module):
    """V8/V12 原版 ResNet50 + CBAM (用于加载已有 checkpoint)"""
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.3, 0.2)):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.num_features = self.backbone.fc.in_features  # 2048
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
            proj = self.projection_head(features)
            return logits, features, proj
        return logits


class ConvNeXtModel(nn.Module):
    """ConvNeXt-Base 用于加载 V12 checkpoint"""
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.3, 0.2)):
        super().__init__()
        from torchvision.models import convnext_base, ConvNeXt_Base_Weights
        self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.num_features = 1024

        self.backbone.classifier = nn.Identity()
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
        print("  📦 ConvNeXt-Base 模型初始化", flush=True)

    def forward_features(self, x):
        features = self.backbone.features
        x = features[0](x)
        x = features[1](x)
        x = features[2](x)
        x = features[3](x)
        x = features[4](x)
        x = features[5](x)
        x = self.cbam3(x)
        x = features[6](x)
        x = features[7](x)
        x = self.cbam4(x)
        x = self.backbone.avgpool(x)
        x = x.flatten(1)
        return x

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            proj = self.projection_head(features)
            return logits, features, proj
        return logits


class EfficientNetV2Model(nn.Module):
    """EfficientNetV2-S + CBAM + 分类头 (22M 参数，适合小数据)"""
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.35, 0.2)):
        super().__init__()
        from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
        self.backbone = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        self.num_features = 1280  # EfficientNetV2-S 最后特征维度

        # 去掉原始分类头
        self.backbone.classifier = nn.Identity()

        # EfficientNetV2-S features 是一个 Sequential:
        # features[0]: conv_stem → 24ch
        # features[1-3]: stages (逐步增加通道数)
        # features[4]: 160ch
        # features[5]: 256ch
        # features[6]: stage → 512ch → 但实际 EfficientNetV2-S 的中间通道可能不同
        # features[7]: conv_head → 1280ch
        # 安全做法: CBAM 只加在最后特征上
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
        total = sum(p.numel() for p in self.parameters())
        print(f"  📦 EfficientNetV2-S 预训练权重 (参数: {total:,})", flush=True)

    def forward_features(self, x):
        x = self.backbone.features(x)
        x = self.cbam_final(x)
        x = self.backbone.avgpool(x)
        x = x.flatten(1)
        return x

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            proj = self.projection_head(features)
            return logits, features, proj
        return logits


# ============================================================================
# 第四部分: 数据集 & 增强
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
            if not os.path.exists(class_dir):
                continue
            label = self.class_to_idx[class_name]
            for patient_folder in sorted(os.listdir(class_dir)):
                patient_path = os.path.join(class_dir, patient_folder)
                if not os.path.isdir(patient_path):
                    continue
                patient_id = f"{class_name}_{patient_folder}"
                for img_file in sorted(os.listdir(patient_path)):
                    if img_file.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff')):
                        img_path = os.path.join(patient_path, img_file)
                        self.samples.append((img_path, label, patient_id))
                        self.labels.append(label)
        counts = Counter(self.labels)
        print(f"  ✓ 加载 {len(self.samples)} 个样本", flush=True)
        print(f"    Normal: {counts.get(0,0)}, Simple: {counts.get(1,0)}, Complex: {counts.get(2,0)}", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, patient_id = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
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
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
        ]
        if use_ultrasound_aug:
            transform_list.extend([
                SpeckleNoise(std_range=(0.03, 0.08)),
                GammaCorrection(gamma_range=(0.8, 1.3)),
            ])
        transform_list.extend([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ])
        return transforms.Compose(transform_list)
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_tta_transforms(img_size=448):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return [
        transforms.Compose([transforms.Resize((img_size, img_size)),
                            transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)),
                            transforms.RandomHorizontalFlip(p=1.0),
                            transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 32, img_size + 32)),
                            transforms.CenterCrop(img_size),
                            transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 64, img_size + 64)),
                            transforms.CenterCrop(img_size),
                            transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)),
                            transforms.RandomVerticalFlip(p=1.0),
                            transforms.ToTensor(), norm]),
    ]


class TTADataset(Dataset):
    def __init__(self, base_dataset, tta_transforms):
        self.base_dataset = base_dataset
        self.tta_transforms = tta_transforms

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img_path, label, patient_id = self.base_dataset.samples[idx]
        image = Image.open(img_path).convert('RGB')
        augmented = [t(image) for t in self.tta_transforms]
        return torch.stack(augmented), label, patient_id


# ============================================================================
# 第五部分: 损失函数 & 工具
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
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
            loss = self.alpha[targets] * loss
        return loss.mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        bs = features.shape[0]
        if bs <= 1:
            return torch.tensor(0.0, device=device)
        features = F.normalize(features, dim=1)
        sim = torch.matmul(features, features.T) / self.temperature
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = 1.0 - torch.eye(bs, device=device)
        mask = mask * logits_mask
        logits_max, _ = sim.max(dim=1, keepdim=True)
        logits = sim - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        mean_log_prob = (mask * log_prob).sum(1) / torch.clamp(mask.sum(1), min=1.0)
        return -mean_log_prob.mean()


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
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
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
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            scale = self.current_epoch / self.warmup_epochs
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = base_lr * scale
        else:
            progress = (self.current_epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            cosine_val = 0.5 * (1 + np.cos(np.pi * progress))
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = self.min_lr + (base_lr - self.min_lr) * cosine_val

    def get_lr(self):
        return self.optimizer.param_groups[-1]['lr']


# ============================================================================
# 第六部分: 训练 & 评估
# ============================================================================

def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    ema=None, use_augmix=True, mixup_alpha=0.3,
                    supcon_loss_fn=None, supcon_weight=0.15):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    n_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images, labels = batch[0].to(device), batch[1].to(device)
        if images.size(0) <= 1:
            continue

        optimizer.zero_grad()
        use_mix = False

        if use_augmix:
            r = random.random()
            if r < 0.2:
                images_aug, y_a, y_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
                use_mix = True
                if supcon_loss_fn:
                    logits, _, proj = model(images_aug, return_features=True)
                else:
                    logits = model(images_aug)
                cls_loss = mixed_criterion(criterion, logits, y_a, y_b, lam)
            elif r < 0.3:
                images_aug, y_a, y_b, lam = cutmix_data(images, labels, alpha=1.0)
                use_mix = True
                if supcon_loss_fn:
                    logits, _, proj = model(images_aug, return_features=True)
                else:
                    logits = model(images_aug)
                cls_loss = mixed_criterion(criterion, logits, y_a, y_b, lam)
            else:
                if supcon_loss_fn:
                    logits, _, proj = model(images, return_features=True)
                else:
                    logits = model(images)
                cls_loss = criterion(logits, labels)
        else:
            if supcon_loss_fn:
                logits, _, proj = model(images, return_features=True)
            else:
                logits = model(images)
            cls_loss = criterion(logits, labels)

        con_loss = torch.tensor(0.0, device=device)
        if supcon_loss_fn and not use_mix:
            con_loss = supcon_loss_fn(proj, labels)

        loss = cls_loss + supcon_weight * con_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if ema:
            ema.update()

        running_loss += loss.item()
        n_batches += 1

        with torch.no_grad():
            if use_mix:
                preds = torch.argmax(model(images), dim=1)
            else:
                preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        if (batch_idx + 1) % 100 == 0:
            print(f"    batch {batch_idx+1}/{len(dataloader)}, "
                  f"loss={running_loss/n_batches:.4f}", flush=True)

    n = max(n_batches, 1)
    return running_loss / n, accuracy_score(all_labels, all_preds)


def compute_metrics(all_labels, all_preds, all_probs, all_patient_ids=None):
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    per_class_recall = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    per_class_precision = cm.diagonal() / (cm.sum(axis=0) + 1e-8)

    specificities = []
    for c in range(3):
        tp = cm[c, c]; fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        specificities.append(tn / (tn + fp + 1e-8))

    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        auc_per = [roc_auc_score((all_labels == c).astype(int), all_probs[:, c]) for c in range(3)]
    except Exception:
        auc = 0.0; auc_per = [0.0, 0.0, 0.0]

    return {
        'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1,
        'auc_macro': auc, 'auc_per_class': auc_per,
        'confusion_matrix': cm,
        'per_class_recall': per_class_recall,
        'per_class_precision': per_class_precision,
        'specificities': np.array(specificities),
        'all_labels': all_labels, 'all_preds': all_preds, 'all_probs': all_probs,
        'all_patient_ids': all_patient_ids,
    }


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_probs, all_patient_ids = [], [], [], []

    for batch in dataloader:
        images, labels = batch[0].to(device), batch[1]
        patient_ids = batch[2] if len(batch) > 2 else [None] * len(labels)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
        all_patient_ids.extend(patient_ids)

    return compute_metrics(
        np.array(all_labels), np.array(all_preds),
        np.array(all_probs), all_patient_ids)


@torch.no_grad()
def evaluate_model_with_loss(model, dataloader, criterion, device):
    """Evaluate validation metrics and validation loss for training-curve CSV."""
    model.eval()
    all_preds, all_labels, all_probs, all_patient_ids = [], [], [], []
    running_loss = 0.0
    n_samples = 0

    for batch in dataloader:
        images = batch[0].to(device)
        labels_device = batch[1].to(device)
        labels_cpu = batch[1]
        patient_ids = batch[2] if len(batch) > 2 else [None] * len(labels_cpu)

        outputs = model(images)
        loss = criterion(outputs, labels_device)
        probs = F.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)

        bs = images.size(0)
        running_loss += loss.item() * bs
        n_samples += bs
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels_cpu.numpy())
        all_probs.extend(probs.cpu().numpy())
        all_patient_ids.extend(patient_ids)

    metrics = compute_metrics(
        np.array(all_labels), np.array(all_preds),
        np.array(all_probs), all_patient_ids)
    metrics['loss'] = running_loss / max(n_samples, 1)
    return metrics


def append_history_csv(csv_path, row):
    fieldnames = [
        'model_name', 'epoch', 'lr',
        'train_loss', 'train_acc',
        'val_loss', 'val_acc', 'val_macro_f1', 'val_macro_auc',
        'val_recall_normal', 'val_recall_simple', 'val_recall_complex',
        'is_best',
    ]
    exists = os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_training_curves(csv_path, out_dir, model_name):
    rows = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['model_name'] == model_name:
                rows.append(row)
    if not rows:
        return

    epochs = np.array([int(r['epoch']) for r in rows])
    train_loss = np.array([float(r['train_loss']) for r in rows])
    val_loss = np.array([float(r['val_loss']) for r in rows])
    train_acc = np.array([float(r['train_acc']) for r in rows])
    val_acc = np.array([float(r['val_acc']) for r in rows])
    val_f1 = np.array([float(r['val_macro_f1']) for r in rows])
    val_auc = np.array([float(r['val_macro_auc']) for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, label='Train loss', color='#3568A8', lw=2)
    ax.plot(epochs, val_loss, label='Val loss', color='#D08B2E', lw=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{model_name}: loss curves')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(epochs, train_acc, label='Train accuracy', color='#3568A8', lw=2)
    ax.plot(epochs, val_acc, label='Val accuracy', color='#D08B2E', lw=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1)
    ax.set_title(f'{model_name}: accuracy curves')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.plot(epochs, val_f1, label='Val macro F1', color='#3A8D5D', lw=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Macro F1')
    ax.set_ylim(0, 1)
    ax.set_title(f'{model_name}: validation F1')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    ax.plot(epochs, val_auc, label='Val macro AUC', color='#8E6BBE', lw=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Macro AUC')
    ax.set_ylim(0, 1)
    ax.set_title(f'{model_name}: validation AUC')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    png_path = os.path.join(out_dir, f'{model_name}_training_curves.png')
    pdf_path = os.path.join(out_dir, f'{model_name}_training_curves.pdf')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def evaluate_model_tta(model, dataset, device, tta_transforms, batch_size=6):
    model.eval()
    tta_dataset = TTADataset(dataset, tta_transforms)
    loader = DataLoader(tta_dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    all_labels, all_probs, all_patient_ids = [], [], []

    for batch in loader:
        images_stack, labels, patient_ids = batch
        B, N, C, H, W = images_stack.shape
        images_flat = images_stack.view(B * N, C, H, W).to(device)
        outputs = model(images_flat)
        probs = F.softmax(outputs, dim=1).view(B, N, -1).mean(dim=1)
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
        all_patient_ids.extend(patient_ids)

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.argmax(all_probs, axis=1)

    return compute_metrics(all_labels, all_preds, all_probs, all_patient_ids)


@torch.no_grad()
def get_ensemble_probs_tta(models, dataset, device, tta_transforms,
                            batch_size=6, model_weights=None):
    """多模型加权集成"""
    all_model_probs = []

    for i, model in enumerate(models):
        model.eval()
        print(f"  集成模型 {i+1}/{len(models)} TTA 推理...", flush=True)
        tta_dataset = TTADataset(dataset, tta_transforms)
        loader = DataLoader(tta_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

        model_probs = []
        model_labels = []
        model_pids = []

        for batch in loader:
            images_stack, labels, patient_ids = batch
            B, N, C, H, W = images_stack.shape
            images_flat = images_stack.view(B * N, C, H, W).to(device)
            outputs = model(images_flat)
            probs = F.softmax(outputs, dim=1).view(B, N, -1).mean(dim=1)
            model_probs.extend(probs.cpu().numpy())
            model_labels.extend(labels.numpy())
            model_pids.extend(patient_ids)

        all_model_probs.append(np.array(model_probs))

    # 加权平均
    if model_weights is None:
        model_weights = np.ones(len(models)) / len(models)
    else:
        model_weights = np.array(model_weights)
        model_weights = model_weights / model_weights.sum()

    ensemble_probs = np.zeros_like(all_model_probs[0])
    for i, w in enumerate(model_weights):
        ensemble_probs += w * all_model_probs[i]

    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    labels = np.array(model_labels)

    return labels, ensemble_probs, ensemble_preds, model_pids, all_model_probs


# ============================================================================
# 第七部分: 病人级决策
# ============================================================================

def patient_level_with_strategy(labels, probs, patient_ids,
                                strategy='mean', class_bias=None,
                                top_k_ratio=0.33, confidence_power=2.0,
                                softmax_temperature=0.2):
    patient_data = defaultdict(lambda: {'labels': [], 'probs': []})
    for label, prob, pid in zip(labels, probs, patient_ids):
        patient_data[pid]['labels'].append(label)
        patient_data[pid]['probs'].append(prob)

    patient_true, patient_pred, patient_probs_agg = [], [], []

    for pid, data in patient_data.items():
        true_label = int(data['labels'][0])
        probs_array = np.array(data['probs'])
        n_frames = len(probs_array)

        if strategy == 'mean':
            avg_probs = np.mean(probs_array, axis=0)
        elif strategy == 'confidence_weighted':
            max_probs = np.max(probs_array, axis=1)
            weights = max_probs ** confidence_power
            weights = weights / (weights.sum() + 1e-8)
            avg_probs = np.average(probs_array, axis=0, weights=weights)
        elif strategy == 'top_k':
            k = max(3, int(n_frames * top_k_ratio))
            max_probs = np.max(probs_array, axis=1)
            top_indices = np.argsort(max_probs)[-k:]
            avg_probs = np.mean(probs_array[top_indices], axis=0)
        elif strategy == 'median':
            avg_probs = np.median(probs_array, axis=0)
            avg_probs = avg_probs / (avg_probs.sum() + 1e-8)
        elif strategy == 'trimmed_mean':
            trim = max(1, n_frames // 10)
            if n_frames > 2 * trim + 1:
                sorted_probs = np.sort(probs_array, axis=0)
                avg_probs = np.mean(sorted_probs[trim:-trim], axis=0)
            else:
                avg_probs = np.mean(probs_array, axis=0)
        elif strategy == 'softmax_weighted':
            max_probs = np.max(probs_array, axis=1)
            exp_probs = np.exp((max_probs - max_probs.max()) / softmax_temperature)
            weights = exp_probs / (exp_probs.sum() + 1e-8)
            avg_probs = np.average(probs_array, axis=0, weights=weights)
        elif strategy == 'top_k_per_class':
            avg_probs = np.zeros(3)
            k = max(3, int(n_frames * top_k_ratio))
            for c in range(3):
                top_indices = np.argsort(probs_array[:, c])[-k:]
                avg_probs[c] = np.mean(probs_array[top_indices, c])
            avg_probs = avg_probs / (avg_probs.sum() + 1e-8)
        elif strategy == 'max_voting':
            frame_preds = np.argmax(probs_array, axis=1)
            votes = np.bincount(frame_preds, minlength=3)
            avg_probs = votes.astype(float) / (votes.sum() + 1e-8)
        elif strategy == 'geometric_mean':
            log_probs = np.log(probs_array + 1e-10)
            avg_log = np.mean(log_probs, axis=0)
            avg_probs = np.exp(avg_log)
            avg_probs = avg_probs / (avg_probs.sum() + 1e-8)
        else:
            avg_probs = np.mean(probs_array, axis=0)

        if class_bias is not None:
            avg_probs = avg_probs * np.array(class_bias)
            avg_probs = avg_probs / (avg_probs.sum() + 1e-8)

        pred_label = int(np.argmax(avg_probs))
        patient_true.append(true_label)
        patient_pred.append(pred_label)
        patient_probs_agg.append(avg_probs)

    patient_true = np.array(patient_true)
    patient_pred = np.array(patient_pred)
    patient_probs_agg = np.array(patient_probs_agg)

    acc = accuracy_score(patient_true, patient_pred)
    _, _, f1, _ = precision_recall_fscore_support(
        patient_true, patient_pred, average='macro', zero_division=0)
    cm = confusion_matrix(patient_true, patient_pred, labels=[0, 1, 2])
    per_class_recall = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    per_class_precision = cm.diagonal() / (cm.sum(axis=0) + 1e-8)

    specificities = []
    for c in range(3):
        tp = cm[c, c]; fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp; tn = cm.sum() - tp - fn - fp
        specificities.append(tn / (tn + fp + 1e-8))

    try:
        auc = roc_auc_score(patient_true, patient_probs_agg, multi_class='ovr', average='macro')
        auc_per = [roc_auc_score((patient_true == c).astype(int), patient_probs_agg[:, c]) for c in range(3)]
    except Exception:
        auc = 0.0; auc_per = [0.0, 0.0, 0.0]

    return {
        'acc': float(acc), 'f1': float(f1), 'auc': float(auc),
        'per_class_recall': per_class_recall.tolist(),
        'per_class_precision': per_class_precision.tolist(),
        'specificities': [float(s) for s in specificities],
        'auc_per_class': [float(a) for a in auc_per],
        'confusion_matrix': cm.tolist(),
        'n_patients': len(patient_data),
    }


def search_best_strategy_v2(labels, probs, patient_ids, log_fn, dataset_name='验证集'):
    """V13 增强版策略搜索: 更精细的 bias 网格 + top_k_ratio 搜索"""
    log_fn(f"\n{'='*80}")
    log_fn(f"🔍 在{dataset_name}上搜索最佳病人级决策策略 (V13 增强)")
    log_fn(f"{'='*80}")

    strategies = ['mean', 'confidence_weighted', 'top_k', 'median',
                  'trimmed_mean', 'softmax_weighted', 'top_k_per_class',
                  'max_voting', 'geometric_mean']

    # 更精细的 bias 网格
    biases = [
        None,
        [1.0, 1.05, 1.0], [1.0, 1.1, 1.0], [1.0, 1.15, 1.0],
        [1.0, 1.2, 1.0], [1.0, 1.3, 1.0], [1.0, 1.4, 1.0],
        [1.0, 1.1, 0.95], [1.0, 1.15, 0.95], [1.0, 1.2, 0.95],
        [1.0, 1.1, 0.9], [1.0, 1.2, 0.9], [1.0, 1.3, 0.9],
        [0.95, 1.1, 1.0], [0.95, 1.15, 1.0], [0.95, 1.2, 1.0],
        [0.9, 1.1, 1.0], [0.9, 1.2, 1.0], [0.9, 1.3, 1.0],
        [0.9, 1.1, 1.1], [0.9, 1.15, 1.1], [0.9, 1.2, 1.1],
        [0.85, 1.2, 1.0], [0.85, 1.3, 1.0], [0.85, 1.2, 1.1],
        [0.85, 1.4, 0.95], [0.8, 1.5, 1.0],
        [1.0, 1.5, 0.9], [1.0, 1.8, 0.7], [1.0, 2.0, 0.8],
        # 新增: 更精细地调 Simple 偏置
        [0.95, 1.05, 0.95], [0.95, 1.1, 0.95],
        [0.9, 1.05, 1.05], [0.9, 1.1, 1.05],
        [0.95, 1.15, 0.9], [0.95, 1.25, 0.9],
    ]

    results = []
    for strategy in strategies:
        for bias in biases:
            # 对 top_k 额外搜索不同 ratio
            if strategy in ['top_k', 'top_k_per_class']:
                for ratio in [0.2, 0.25, 0.33, 0.4, 0.5]:
                    pm = patient_level_with_strategy(
                        labels, probs, patient_ids,
                        strategy=strategy, class_bias=bias, top_k_ratio=ratio)
                    results.append({
                        'strategy': f"{strategy}(r={ratio})", 'bias': bias,
                        'f1': pm['f1'], 'acc': pm['acc'], 'auc': pm['auc'],
                        'normal_r': pm['per_class_recall'][0],
                        'simple_r': pm['per_class_recall'][1],
                        'complex_r': pm['per_class_recall'][2],
                        'min_recall': min(pm['per_class_recall']),
                        'raw_strategy': strategy, 'top_k_ratio': ratio,
                    })
            elif strategy == 'softmax_weighted':
                for temp in [0.1, 0.15, 0.2, 0.3, 0.5]:
                    pm = patient_level_with_strategy(
                        labels, probs, patient_ids,
                        strategy=strategy, class_bias=bias, softmax_temperature=temp)
                    results.append({
                        'strategy': f"{strategy}(t={temp})", 'bias': bias,
                        'f1': pm['f1'], 'acc': pm['acc'], 'auc': pm['auc'],
                        'normal_r': pm['per_class_recall'][0],
                        'simple_r': pm['per_class_recall'][1],
                        'complex_r': pm['per_class_recall'][2],
                        'min_recall': min(pm['per_class_recall']),
                        'raw_strategy': strategy, 'top_k_ratio': 0.33,
                    })
            else:
                pm = patient_level_with_strategy(
                    labels, probs, patient_ids,
                    strategy=strategy, class_bias=bias)
                results.append({
                    'strategy': strategy, 'bias': bias,
                    'f1': pm['f1'], 'acc': pm['acc'], 'auc': pm['auc'],
                    'normal_r': pm['per_class_recall'][0],
                    'simple_r': pm['per_class_recall'][1],
                    'complex_r': pm['per_class_recall'][2],
                    'min_recall': min(pm['per_class_recall']),
                    'raw_strategy': strategy, 'top_k_ratio': 0.33,
                })

    log_fn(f"  总共搜索 {len(results)} 种配置")

    results.sort(key=lambda x: x['f1'], reverse=True)
    log_fn(f"\n  📊 Top 20 配置 (按 F1):")
    log_fn(f"  {'Strategy':<28} {'Bias':<28} {'F1':>6} {'Acc':>6} {'NorR':>6} {'SimR':>6} {'ComR':>6}")
    log_fn(f"  {'-'*115}")
    for r in results[:20]:
        bias_str = str(r['bias']) if r['bias'] else 'None'
        log_fn(f"  {r['strategy']:<28} {bias_str:<28} {r['f1']:.4f} {r['acc']:.4f} "
               f"{r['normal_r']:.4f} {r['simple_r']:.4f} {r['complex_r']:.4f}")

    # 综合评分: F1 * 0.6 + min_recall * 0.4
    for r in results:
        r['composite'] = r['f1'] * 0.6 + r['min_recall'] * 0.4
    results.sort(key=lambda x: x['composite'], reverse=True)

    best = results[0]
    log_fn(f"\n  ✅ 最佳综合配置: {best['strategy']}, bias={best['bias']}")
    log_fn(f"    F1={best['f1']:.4f}, Acc={best['acc']:.4f}")
    log_fn(f"    Normal={best['normal_r']:.4f}, Simple={best['simple_r']:.4f}, Complex={best['complex_r']:.4f}")

    return best, results


# ============================================================================
# 第八部分: 打印
# ============================================================================

def print_metrics(metrics, title, log_fn, class_names=None):
    if class_names is None:
        class_names = ['Normal', 'Simple', 'Complex']

    log_fn(f"\n{'='*80}")
    log_fn(f"📊 {title}")
    log_fn(f"{'='*80}")
    log_fn(f"  Accuracy:     {metrics['acc']:.4f} ({metrics['acc']*100:.2f}%)")
    log_fn(f"  Macro F1:     {metrics['f1']:.4f}")
    log_fn(f"  Macro AUC:    {metrics['auc_macro']:.4f}")

    log_fn(f"\n  📈 每类指标:")
    log_fn(f"  {'类别':<12} {'Recall':<14} {'Precision':<14} {'AUC':<10}")
    log_fn(f"  {'-'*50}")
    for i, name in enumerate(class_names):
        log_fn(f"  {name:<12} {metrics['per_class_recall'][i]:.4f} ({metrics['per_class_recall'][i]*100:.1f}%)  "
               f"{metrics['per_class_precision'][i]:.4f} ({metrics['per_class_precision'][i]*100:.1f}%)  "
               f"{metrics['auc_per_class'][i]:.4f}")

    log_fn(f"\n  🔢 混淆矩阵:")
    cm = np.array(metrics['confusion_matrix']) if not isinstance(metrics['confusion_matrix'], np.ndarray) else metrics['confusion_matrix']
    header = "  " + " " * 16 + "".join([f"{'预测'+n:<14}" for n in class_names])
    log_fn(header)
    for i, name in enumerate(class_names):
        row = f"  {'真实'+name:<16}" + "".join([f"{int(cm[i,j]):<14d}" for j in range(3)])
        log_fn(row)


def print_patient_metrics(pm, title, log_fn, class_names=None):
    if class_names is None:
        class_names = ['Normal', 'Simple', 'Complex']

    log_fn(f"\n{'='*80}")
    log_fn(f"📊 {title}")
    log_fn(f"{'='*80}")
    log_fn(f"  病人数: {pm['n_patients']}")
    log_fn(f"  Accuracy: {pm['acc']:.4f} ({pm['acc']*100:.2f}%)")
    log_fn(f"  Macro F1:  {pm['f1']:.4f}")
    log_fn(f"  Macro AUC: {pm['auc']:.4f}")

    log_fn(f"\n  📈 每类指标:")
    log_fn(f"  {'类别':<12} {'Recall':<14} {'Precision':<14} {'AUC':<10}")
    log_fn(f"  {'-'*50}")
    for i, name in enumerate(class_names):
        log_fn(f"  {name:<12} {pm['per_class_recall'][i]:.4f} ({pm['per_class_recall'][i]*100:.1f}%)  "
               f"{pm['per_class_precision'][i]:.4f} ({pm['per_class_precision'][i]*100:.1f}%)  "
               f"{pm['auc_per_class'][i]:.4f}")

    log_fn(f"\n  🔢 混淆矩阵:")
    cm = pm['confusion_matrix']
    header = "  " + " " * 16 + "".join([f"{'预测'+n:<14}" for n in class_names])
    log_fn(header)
    for i, name in enumerate(class_names):
        row = f"  {'真实'+name:<16}" + "".join([f"{int(cm[i][j]):<14d}" for j in range(3)])
        log_fn(row)


# ============================================================================
# 第九部分: ConvNeXt-B 训练函数
# ============================================================================

def train_convnext(model, train_loader, val_loader, config, device,
                   log_fn, model_name='convnext_b', save_dir='checkpoints'):
    """训练 ConvNeXt-B。"""
    class_weights = torch.tensor(config['class_weights'], device=device)
    criterion = FocalLoss(alpha=class_weights, gamma=config['focal_gamma'],
                          label_smoothing=config['label_smoothing'])
    supcon_fn = SupConLoss(temperature=config['supcon_temperature']) if config['use_supcon'] else None

    base_lr = config['base_lr']

    # ConvNeXt-B 分层学习率: backbone 慢学，CBAM/投影头/分类头快学
    backbone_params = list(model.backbone.features.parameters())
    head_params = list(model.cbam3.parameters()) + list(model.cbam4.parameters()) + \
                  list(model.projection_head.parameters()) + \
                  list(model.classifier.parameters())

    # 将 backbone 分成前半和后半
    n_backbone = len(backbone_params)
    early_params = backbone_params[:n_backbone // 2]
    late_params = backbone_params[n_backbone // 2:]

    early_ids = set(id(p) for p in early_params)
    late_ids = set(id(p) for p in late_params)
    head_params_clean = [p for p in head_params if id(p) not in early_ids and id(p) not in late_ids]

    optimizer = optim.AdamW([
        {'params': early_params, 'lr': base_lr * 0.01},
        {'params': late_params, 'lr': base_lr * 0.1},
        {'params': head_params_clean, 'lr': base_lr},
    ], weight_decay=config['weight_decay'])

    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=config['warmup_epochs'],
                                      total_epochs=config['num_epochs'], min_lr=1e-7)
    ema = EMA(model, decay=config['ema_decay'])

    best_val_f1 = 0.0
    patience_counter = 0
    start_epoch = 0
    best_path = os.path.join(save_dir, f'{model_name}_best.pth')
    last_path = os.path.join(save_dir, f'{model_name}_last_checkpoint.pth')
    completed_path = os.path.join(save_dir, f'{model_name}_completed.json')
    history_csv = os.path.join(save_dir, 'training_history.csv')

    if config.get('resume', False) and os.path.exists(completed_path) and os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt['model_state_dict'])
        log_fn(f"  ↩️ [{model_name}] 已完成，直接加载最佳模型: "
               f"Epoch {best_ckpt.get('epoch', 'NA')}, F1={best_ckpt.get('best_f1', 0.0):.4f}")
        plot_training_curves(history_csv, save_dir, model_name)
        return model, float(best_ckpt.get('best_f1', 0.0))

    if config.get('resume', False) and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.current_epoch = int(ckpt.get('scheduler_current_epoch', ckpt.get('epoch_completed', 0)))
        best_val_f1 = float(ckpt.get('best_val_f1', 0.0))
        patience_counter = int(ckpt.get('patience_counter', 0))
        start_epoch = int(ckpt.get('epoch_completed', 0))
        if 'ema_shadow' in ckpt:
            ema.shadow = {k: v.to(device) for k, v in ckpt['ema_shadow'].items()}
            ema.backup = {}
        log_fn(f"  ↩️ [{model_name}] 从断点继续: 已完成 Epoch {start_epoch}, "
               f"best_val_f1={best_val_f1:.4f}, patience={patience_counter}")

    for epoch in range(start_epoch, config['num_epochs']):
        current_lr = scheduler.get_lr()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            ema=ema, use_augmix=config['use_augmix'],
            mixup_alpha=config['mixup_alpha'],
            supcon_loss_fn=supcon_fn, supcon_weight=config['supcon_weight'])

        scheduler.step()

        ema.apply_shadow()
        val_metrics = evaluate_model_with_loss(model, val_loader, criterion, device)
        ema.restore()

        log_fn(f"\n  [{model_name}] Epoch {epoch+1}/{config['num_epochs']} (lr={current_lr:.2e})")
        log_fn(f"    训练 Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        log_fn(f"    验证 Loss={val_metrics['loss']:.4f}, F1={val_metrics['f1']:.4f}, "
               f"Acc={val_metrics['acc']:.4f}, AUC={val_metrics['auc_macro']:.4f}")
        log_fn(f"    Recall: N={val_metrics['per_class_recall'][0]:.3f}, "
               f"S={val_metrics['per_class_recall'][1]:.3f}, "
               f"C={val_metrics['per_class_recall'][2]:.3f}")

        is_best = 0
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            ema.apply_shadow()
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'best_f1': best_val_f1,
                'model_name': model_name,
            }, best_path)
            ema.restore()
            log_fn(f"    ✅ 新最佳 F1={best_val_f1:.4f}")
            patience_counter = 0
            is_best = 1
        else:
            patience_counter += 1

        append_history_csv(history_csv, {
            'model_name': model_name,
            'epoch': epoch + 1,
            'lr': current_lr,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_metrics['loss'],
            'val_acc': val_metrics['acc'],
            'val_macro_f1': val_metrics['f1'],
            'val_macro_auc': val_metrics['auc_macro'],
            'val_recall_normal': val_metrics['per_class_recall'][0],
            'val_recall_simple': val_metrics['per_class_recall'][1],
            'val_recall_complex': val_metrics['per_class_recall'][2],
            'is_best': is_best,
        })

        torch.save({
            'epoch_completed': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_current_epoch': scheduler.current_epoch,
            'ema_shadow': ema.shadow,
            'best_val_f1': best_val_f1,
            'patience_counter': patience_counter,
            'model_name': model_name,
            'config': config,
        }, last_path)
        log_fn(f"    💾 已保存断点: {last_path}")

        if patience_counter >= config['early_stopping_patience']:
            log_fn(f"    🛑 Early stopping at epoch {epoch+1}")
            break

    # 加载最佳
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])
    log_fn(f"  ✓ [{model_name}] 最佳模型: Epoch {best_ckpt['epoch']}, F1={best_ckpt['best_f1']:.4f}")
    plot_training_curves(history_csv, save_dir, model_name)
    log_fn(f"  📈 [{model_name}] 训练曲线已保存: {save_dir}/{model_name}_training_curves.png")
    with open(completed_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_name': model_name,
            'completed_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'best_epoch': int(best_ckpt['epoch']),
            'best_f1': float(best_ckpt['best_f1']),
        }, f, ensure_ascii=False, indent=2)

    return model, best_val_f1


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ============================================================================
# 第十部分: 历史模型加载函数保留但主流程禁用
# ============================================================================

def load_v12_models(device, val_loader, log_fn):
    """加载 V12 已训练好的所有模型"""
    loaded_models = []
    model_infos = []

    # 1. 寻找 V12 checkpoint 目录，过滤掉没有权重的空壳目录
    v12_dirs = sorted(glob.glob('checkpoints/heart_3class_v12_*'))
    valid_v12_dirs = []
    for d in v12_dirs:
        # 只要目录里面有 .pth 模型文件，就认为是有效的
        if glob.glob(os.path.join(d, '*.pth')):
            valid_v12_dirs.append(d)

    if not valid_v12_dirs:
        log_fn("  ⚠️ 未找到包含已训练模型权重的 V12 checkpoint 目录")
        return loaded_models, model_infos

    # 加载所有有效 V12 目录的模型（不同目录 = 不同训练批次 = 集成多样性）
    log_fn(f"  📂 找到 {len(valid_v12_dirs)} 个有效 V12 目录，全部加载:")
    for d in valid_v12_dirs:
        log_fn(f"    {d}")

    loaded_paths = set()  # 避免重复加载同一个文件

    # 2. 加载所有目录里的 ResNet50 模型
    for v12_dir in valid_v12_dirs:
        dir_tag = os.path.basename(v12_dir)
        for pattern in ['resnet50_seed*_best.pth']:
            for path in sorted(glob.glob(os.path.join(v12_dir, pattern))):
                if path in loaded_paths:
                    continue
                try:
                    model = ResNet50Model(num_classes=3).to(device)
                    ckpt = torch.load(path, map_location=device, weights_only=False)
                    model.load_state_dict(ckpt['model_state_dict'])
                    val_metrics = evaluate_model(model, val_loader, device)
                    if val_metrics['f1'] > 0.70:
                        loaded_models.append(model)
                        info = f"ResNet50 ({dir_tag}/{os.path.basename(path)}): Val F1={val_metrics['f1']:.4f}"
                        model_infos.append(info)
                        loaded_paths.add(path)
                        log_fn(f"  ✅ {info}")
                    else:
                        log_fn(f"  ⚠️ {path}: Val F1={val_metrics['f1']:.4f} 太低，跳过")
                except Exception as e:
                    log_fn(f"  ⚠️ 加载失败: {path} ({e})")

    # 3. 加载所有目录里的 ConvNeXt 模型
    for v12_dir in valid_v12_dirs:
        dir_tag = os.path.basename(v12_dir)
        for path in sorted(glob.glob(os.path.join(v12_dir, 'convnext_base_best.pth'))):
            if path in loaded_paths:
                continue
            try:
                model = ConvNeXtModel(num_classes=3).to(device)
                ckpt = torch.load(path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt['model_state_dict'])
                val_metrics = evaluate_model(model, val_loader, device)
                if val_metrics['f1'] > 0.70:
                    loaded_models.append(model)
                    info = f"ConvNeXt ({dir_tag}/convnext_base_best.pth): Val F1={val_metrics['f1']:.4f}"
                    model_infos.append(info)
                    loaded_paths.add(path)
                    log_fn(f"  ✅ {info}")
                else:
                    log_fn(f"  ⚠️ ConvNeXt {dir_tag}: Val F1={val_metrics['f1']:.4f} 太低，跳过")
            except Exception as e:
                log_fn(f"  ⚠️ ConvNeXt 加载失败: {path} ({e})")

    # 4. 也检查 V8 最佳 checkpoint
    for path in sorted(glob.glob('checkpoints/heart_3class_v8*/best_model.pth')):
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            if ckpt.get('best_f1', 0) > 0.65:
                model = ResNet50Model(num_classes=3).to(device)
                model.load_state_dict(ckpt['model_state_dict'])
                val_metrics = evaluate_model(model, val_loader, device)
                # 检查是否已经加载过同样的模型（通过 F1 值判断）
                already_loaded = any(abs(val_metrics['f1'] - float(info.split('F1=')[1][:6])) < 0.001
                                     for info in model_infos if 'ResNet50' in info)
                if not already_loaded and val_metrics['f1'] > 0.70:
                    loaded_models.append(model)
                    info = f"ResNet50-V8 ({os.path.basename(os.path.dirname(path))}): Val F1={val_metrics['f1']:.4f}"
                    model_infos.append(info)
                    log_fn(f"  ✅ {info}")
        except Exception as e:
            pass

    return loaded_models, model_infos


# ============================================================================
# 第十一部分: 主函数
# ============================================================================

def main():
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    parser = argparse.ArgumentParser(
        description='V16 ConvNeXt-B-only clean retraining with checkpoint resume.')
    parser.add_argument(
        '--resume_dir', type=str, default=None,
        help='已有结果目录，例如 checkpoints/heart_3class_v16_convnext_b_only_20260704_101600')
    parser.add_argument(
        '--no_resume', action='store_true',
        help='即使 resume_dir 中存在断点，也从头训练。')
    args = parser.parse_args()

    resume_dir = args.resume_dir.rstrip('/') if args.resume_dir else None
    resume_enabled = bool(resume_dir) and not args.no_resume
    if resume_dir:
        save_dir = resume_dir
    else:
        save_dir = f'checkpoints/heart_3class_v16_convnext_b_only_{timestamp}'

    config = {
        'data_dir': 'datasets/heart_split 2',
        'img_size': 448,
        'num_workers': 4,
        'batch_size': 8,
        'eval_batch_size': 6,
        'base_lr': 3e-5,
        'warmup_epochs': 5,
        'num_epochs': 150,
        'weight_decay': 0.03,
        'label_smoothing': 0.1,
        'focal_gamma': 2.0,
        'class_weights': [1.0, 1.8, 1.8],
        'use_supcon': True,
        'supcon_weight': 0.15,
        'supcon_temperature': 0.07,
        'use_augmix': True,
        'mixup_alpha': 0.3,
        'ema_decay': 0.999,
        'early_stopping_patience': 30,
        'use_tta': True,
        'use_ultrasound_aug': True,
        'convnext_seeds': [42, 123, 2026, 3407, 777],
        'save_dir': save_dir,
        'resume': resume_enabled,
        'resume_dir': resume_dir,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    os.makedirs(config['save_dir'], exist_ok=True)
    log_file = (
        f"train_log_3class_v16_convnext_b_only_resume_{timestamp}.log"
        if resume_enabled else
        f"train_log_3class_v16_convnext_b_only_{timestamp}.log"
    )

    def log_print(msg):
        print(msg, flush=True)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    with open(os.path.join(config['save_dir'], 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2, default=str)

    log_print("=" * 80)
    log_print("🏆 三分类 V16-CONVNEXT-B-ONLY — 固定700例split多seed重训 + 干净集成")
    log_print("=" * 80)
    log_print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_print(f"设备: {config['device']}")
    if config['device'] == 'cuda':
        log_print(f"GPU: {torch.cuda.get_device_name(0)}")
        log_print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log_print("")
    log_print("🔬 V16 设计原则:")
    log_print("  • 只使用 datasets/heart_split 2 的固定 700例 split")
    log_print("  • 从 ImageNet 预训练 ConvNeXt-B 开始训练 5 个 seed")
    log_print("  • 不加载 202603/202604/202605 任何历史 checkpoint")
    log_print("  • 只用验证集选择模型权重、ensemble 类型和 patient-level 策略")
    log_print("  • 测试集只做一次最终评估，禁用 test oracle")
    log_print(f"  • Seeds: {config['convnext_seeds']}")
    log_print(f"  • Resume enabled: {config['resume']}")
    if config['resume']:
        log_print(f"  • Resume dir: {config['resume_dir']}")
    log_print("=" * 80)

    device = torch.device(config['device'])

    log_print("\n📂 加载数据...")
    train_transform = get_transforms(config['img_size'], is_train=True,
                                      use_ultrasound_aug=config['use_ultrasound_aug'])
    val_transform = get_transforms(config['img_size'], is_train=False)

    log_print("  训练集:")
    train_dataset = HeartUltrasound3ClassDataset(
        os.path.join(config['data_dir'], 'train'), transform=train_transform)
    log_print("  验证集:")
    val_dataset = HeartUltrasound3ClassDataset(
        os.path.join(config['data_dir'], 'val'), transform=val_transform)
    log_print("  测试集:")
    test_dataset = HeartUltrasound3ClassDataset(
        os.path.join(config['data_dir'], 'test'), transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                              shuffle=True, num_workers=config['num_workers'],
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                            shuffle=False, num_workers=config['num_workers'], pin_memory=True)

    tta_transforms = get_tta_transforms(config['img_size'])
    all_models = []
    all_model_names = []
    best_val_f1s = []

    log_print("\n" + "🟢" * 40)
    log_print("Phase A: 从同一 700例固定 split 重训 5 个 ConvNeXt-B")
    log_print("🟢" * 40)

    for i, seed in enumerate(config['convnext_seeds']):
        log_print(f"\n{'='*70}")
        log_print(f"  ConvNeXt-B 模型 {i+1}/{len(config['convnext_seeds'])} (seed={seed})")
        log_print(f"{'='*70}")

        set_all_seeds(seed)
        model = ConvNeXtModel(num_classes=3).to(device)
        model_name = f'convnext_b_seed{seed}'

        model, best_f1 = train_convnext(
            model, train_loader, val_loader, config, device,
            log_print, model_name=model_name,
            save_dir=config['save_dir'])

        all_models.append(model)
        best_val_f1s.append(best_f1)
        info = f"ConvNeXt-B (seed={seed}): best Val frame F1={best_f1:.4f}"
        all_model_names.append(info)
        log_print(f"  ✅ {info}")

    log_print("\n" + "🏆" * 40)
    log_print("Phase B: ConvNeXt-B-only ensemble + 验证集策略搜索")
    log_print("🏆" * 40)

    n_models = len(all_models)
    log_print(f"\n  集成模型数: {n_models}")
    for i, name in enumerate(all_model_names):
        log_print(f"    模型 {i+1}: {name}")

    single_results = []
    val_tta_patient_f1s = []
    val_labels_list, val_probs_list = [], []
    val_pids = None

    for i, model in enumerate(all_models):
        log_print(f"\n  --- 单模型 {i+1} Test TTA 评估 ---")
        test_metrics = evaluate_model_tta(model, test_dataset, device, tta_transforms,
                                          batch_size=config['eval_batch_size'])
        print_metrics(test_metrics, f"ConvNeXt-B seed模型 {i+1} Test TTA 帧级结果", log_print)

        test_pm = patient_level_with_strategy(
            test_metrics['all_labels'], test_metrics['all_probs'],
            test_metrics['all_patient_ids'], strategy='mean')
        print_patient_metrics(test_pm, f"ConvNeXt-B seed模型 {i+1} Test 病人级(mean)", log_print)
        single_results.append({'metrics': test_metrics, 'patient': test_pm})

        log_print(f"\n  --- 单模型 {i+1} Val TTA 评估（用于 ensemble 权重，不看 test）---")
        val_metrics = evaluate_model_tta(model, val_dataset, device, tta_transforms,
                                         batch_size=config['eval_batch_size'])
        val_pm = patient_level_with_strategy(
            val_metrics['all_labels'], val_metrics['all_probs'],
            val_metrics['all_patient_ids'], strategy='mean')
        val_tta_patient_f1s.append(val_pm['f1'])
        val_labels_list.append(val_metrics['all_labels'])
        val_probs_list.append(val_metrics['all_probs'])
        if val_pids is None:
            val_pids = val_metrics['all_patient_ids']
        log_print(f"    Val patient mean F1={val_pm['f1']:.4f}, "
                  f"N={val_pm['per_class_recall'][0]:.3f}, "
                  f"S={val_pm['per_class_recall'][1]:.3f}, "
                  f"C={val_pm['per_class_recall'][2]:.3f}")

    val_f1_arr = np.array(val_tta_patient_f1s, dtype=float)
    if np.all(val_f1_arr <= 0):
        model_weights = np.ones(n_models) / n_models
    else:
        shifted = val_f1_arr - val_f1_arr.min()
        model_weights = shifted + 0.05
        model_weights = model_weights / model_weights.sum()
    log_print(f"\n  模型权重 (基于 Val TTA patient F1): {[f'{w:.3f}' for w in model_weights]}")
    log_print(f"  Val patient F1s: {[f'{v:.4f}' for v in val_tta_patient_f1s]}")

    log_print(f"\n  --- {n_models} 个 ConvNeXt-B 等权集成 Test TTA ---")
    ens_labels, ens_probs, ens_preds, ens_pids, all_model_probs_list = get_ensemble_probs_tta(
        all_models, test_dataset, device, tta_transforms, batch_size=config['eval_batch_size'])
    ens_metrics = compute_metrics(ens_labels, ens_preds, ens_probs, ens_pids)
    print_metrics(ens_metrics, f"ConvNeXt-B-only 等权集成 ({n_models}模型) Test TTA 帧级结果", log_print)
    pm_ens_equal = patient_level_with_strategy(ens_labels, ens_probs, ens_pids, strategy='mean')
    print_patient_metrics(pm_ens_equal, "ConvNeXt-B-only 等权集成 Test 病人级(mean)", log_print)

    log_print(f"\n  --- {n_models} 个 ConvNeXt-B 验证集加权集成 Test TTA ---")
    weighted_probs = np.zeros_like(all_model_probs_list[0])
    for i, w in enumerate(model_weights):
        weighted_probs += w * all_model_probs_list[i]
    weighted_preds = np.argmax(weighted_probs, axis=1)
    weighted_metrics = compute_metrics(ens_labels, weighted_preds, weighted_probs, ens_pids)
    print_metrics(weighted_metrics, f"ConvNeXt-B-only 加权集成 ({n_models}模型) Test TTA 帧级结果", log_print)
    pm_ens_weighted = patient_level_with_strategy(ens_labels, weighted_probs, ens_pids, strategy='mean')
    print_patient_metrics(pm_ens_weighted, "ConvNeXt-B-only 加权集成 Test 病人级(mean)", log_print)

    val_ens_probs_equal = np.mean(val_probs_list, axis=0)
    val_ens_probs_weighted = np.zeros_like(val_probs_list[0])
    for i, w in enumerate(model_weights):
        val_ens_probs_weighted += w * val_probs_list[i]

    val_labels = val_labels_list[0]
    val_pm_equal = patient_level_with_strategy(val_labels, val_ens_probs_equal, val_pids, strategy='mean')
    val_pm_weighted = patient_level_with_strategy(val_labels, val_ens_probs_weighted, val_pids, strategy='mean')
    log_print("\n  验证集 ensemble 类型选择:")
    log_print(f"    equal mean Val patient F1={val_pm_equal['f1']:.4f}")
    log_print(f"    weighted mean Val patient F1={val_pm_weighted['f1']:.4f}")

    if val_pm_equal['f1'] > val_pm_weighted['f1']:
        final_ens_type = "equal"
        final_ens_probs = ens_probs
        pm_ens_default = pm_ens_equal
        val_ens_probs = val_ens_probs_equal
        selected_frame_metrics = ens_metrics
        log_print("    ✅ 验证集选择 equal ensemble")
    else:
        final_ens_type = "validation_weighted"
        final_ens_probs = weighted_probs
        pm_ens_default = pm_ens_weighted
        val_ens_probs = val_ens_probs_weighted
        selected_frame_metrics = weighted_metrics
        log_print("    ✅ 验证集选择 validation_weighted ensemble")

    log_print("\n  --- 验证集精细策略搜索（只用 validation）---")
    best_val_strategy, all_val_results = search_best_strategy_v2(
        val_labels, val_ens_probs, val_pids, log_print, dataset_name='验证集(ConvNeXt-B-only ensemble)')

    best_raw_strategy = best_val_strategy.get('raw_strategy', best_val_strategy['strategy'].split('(')[0])
    best_top_k_ratio = best_val_strategy.get('top_k_ratio', 0.33)

    pm_ens_best = patient_level_with_strategy(
        ens_labels, final_ens_probs, ens_pids,
        strategy=best_raw_strategy,
        class_bias=best_val_strategy['bias'],
        top_k_ratio=best_top_k_ratio)
    print_patient_metrics(pm_ens_best,
        f"ConvNeXt-B-only 集成 Test 病人级 验证集最佳策略 ({best_val_strategy['strategy']}, bias={best_val_strategy['bias']})",
        log_print)

    log_print("\n  🚫 已禁用测试集 Oracle 搜索，避免 test-set strategy fitting")

    log_print("\n" + "🏆" * 40)
    log_print("V16 ConvNeXt-B-only 最终结果总结")
    log_print("🏆" * 40)
    log_print(f"\n  {'方案':<52} {'PatF1':>7} {'PatAcc':>7} {'NorR':>7} {'SimR':>7} {'ComR':>7}")
    log_print(f"  {'-'*98}")
    for i, sr in enumerate(single_results):
        pm = sr['patient']
        label = f"ConvNeXt-B seed{config['convnext_seeds'][i]}"
        log_print(f"  {label:<52} {pm['f1']:.4f}  {pm['acc']*100:.1f}%  "
                  f"{pm['per_class_recall'][0]*100:.1f}%  "
                  f"{pm['per_class_recall'][1]*100:.1f}%  "
                  f"{pm['per_class_recall'][2]*100:.1f}%")
    log_print(f"  {'ConvNeXt-B-only ensemble mean ('+final_ens_type+')':<52} {pm_ens_default['f1']:.4f}  {pm_ens_default['acc']*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][0]*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][1]*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][2]*100:.1f}%")
    log_print(f"  {'ConvNeXt-B-only ensemble + val-selected strategy':<52} {pm_ens_best['f1']:.4f}  {pm_ens_best['acc']*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][0]*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][1]*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][2]*100:.1f}%")

    final_results = {
        'version': 'v16_convnext_b_only',
        'protocol': 'locked_700_split + five_seed_convnext_b_retraining + validation_selected_ensemble_and_patient_strategy + no_test_oracle',
        'timestamp': timestamp,
        'data_dir': config['data_dir'],
        'seeds': config['convnext_seeds'],
        'n_models': n_models,
        'model_names': all_model_names,
        'best_val_frame_f1s': [float(x) for x in best_val_f1s],
        'val_tta_patient_f1s': [float(x) for x in val_tta_patient_f1s],
        'model_weights': model_weights.tolist(),
        'ensemble_type': final_ens_type,
        'single_models': [{'name': all_model_names[i],
                           'seed': config['convnext_seeds'][i],
                           'patient_f1': sr['patient']['f1'],
                           'patient_acc': sr['patient']['acc'],
                           'per_class_recall': sr['patient']['per_class_recall'],
                           'confusion_matrix': sr['patient']['confusion_matrix']}
                          for i, sr in enumerate(single_results)],
        'ensemble_frame_f1': float(selected_frame_metrics['f1']),
        'ensemble_frame_auc': float(selected_frame_metrics['auc_macro']),
        'ensemble_patient_default_f1': pm_ens_default['f1'],
        'ensemble_patient_default_acc': pm_ens_default['acc'],
        'ensemble_patient_best_f1': pm_ens_best['f1'],
        'ensemble_patient_best_acc': pm_ens_best['acc'],
        'ensemble_patient_best_auc': pm_ens_best['auc'],
        'ensemble_patient_best_recall': pm_ens_best['per_class_recall'],
        'ensemble_patient_best_precision': pm_ens_best['per_class_precision'],
        'ensemble_patient_best_confusion_matrix': pm_ens_best['confusion_matrix'],
        'best_strategy': best_val_strategy['strategy'],
        'best_bias': best_val_strategy['bias'],
        'best_raw_strategy': best_raw_strategy,
        'best_top_k_ratio': best_top_k_ratio,
        'test_oracle': 'disabled',
        'training_history_csv': os.path.join(config['save_dir'], 'training_history.csv'),
    }

    with open(os.path.join(config['save_dir'], 'test_results.json'), 'w', encoding='utf-8') as f:
        json.dump(final_results, f, ensure_ascii=False, indent=4, default=str)

    np.savez(os.path.join(config['save_dir'], 'test_predictions.npz'),
             true_labels=ens_labels,
             ensemble_probs=final_ens_probs,
             patient_ids=np.array(ens_pids, dtype=object),
             model_weights=model_weights,
             all_model_probs=np.array(all_model_probs_list, dtype=np.float32))

    np.savez(os.path.join(config['save_dir'], 'val_predictions.npz'),
             true_labels=val_labels,
             ensemble_probs=val_ens_probs,
             patient_ids=np.array(val_pids, dtype=object),
             model_weights=model_weights)

    with open(os.path.join(config['save_dir'], 'val_selected_strategy.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'strategy': best_val_strategy['strategy'],
            'raw_strategy': best_raw_strategy,
            'bias': best_val_strategy['bias'],
            'top_k_ratio': best_top_k_ratio,
            'validation_f1': best_val_strategy['f1'],
            'validation_acc': best_val_strategy['acc'],
            'validation_auc': best_val_strategy['auc'],
            'ensemble_type_selected_on_validation': final_ens_type,
            'model_weights': model_weights.tolist(),
            'val_tta_patient_f1s': [float(x) for x in val_tta_patient_f1s],
        }, f, ensure_ascii=False, indent=2, default=str)

    log_print("\n" + "=" * 80)
    log_print("✅ V16 ConvNeXt-B-only clean retraining 完成!")
    log_print(f"结果目录: {config['save_dir']}")
    log_print("=" * 80)


if __name__ == '__main__':
    main()
