#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
三分类 V12 — 多模型集成 + ConvNeXt Backbone
============================================================================
V11 结论:
  ✅ 后处理策略搜索已到天花板 (Oracle F1=0.755)
  ✅ 帧级瓶颈: Simple→Complex 误判 35.9% (1595帧)
  ✅ 帧级 AUC(Simple)=0.735 是核心瓶颈

V12 策略:
  🆕 Phase A: 训练 3 个不同种子的 V8 模型 → 集成
  🆕 Phase B: ConvNeXt-Base backbone 替换 ResNet50
  🆕 Phase C: 最佳集成 + 最佳后处理策略
============================================================================
"""

import os
import sys
import copy
import json
import time
import random
import warnings
import glob
from collections import OrderedDict, Counter, defaultdict

import numpy as np
import torch
import torch.distributed as dist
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
from sklearn.model_selection import KFold
from tqdm import tqdm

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
# 第二部分: 模型定义
# ============================================================================

class ResNet50Model(nn.Module):
    """V8 原版 ResNet50 + CBAM"""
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
    """ConvNeXt-Base backbone + CBAM + 分类头"""
    def __init__(self, num_classes=3, dropout_rates=(0.5, 0.3, 0.2)):
        super().__init__()
        try:
            from torchvision.models import convnext_base, ConvNeXt_Base_Weights
            self.backbone = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1)
            self.backbone_name = 'convnext_base'
            # ConvNeXt-Base 最后特征维度 = 1024
            self.num_features = 1024
            print("  📦 使用 ConvNeXt-Base 预训练权重")
        except Exception as e:
            print(f"  ⚠️ ConvNeXt 不可用 ({e}), 回退到 ResNet50")
            self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            self.backbone_name = 'resnet50_fallback'
            self.num_features = 2048

        if self.backbone_name == 'convnext_base':
            # ConvNeXt 结构: features (7 stages) + avgpool + classifier
            # 去掉原始分类头
            self.backbone.classifier = nn.Identity()
            # ConvNeXt stage 特征: stage2=256, stage3=512, stage4=1024
            # 在 stage3 和 stage4 后加 CBAM
            self.cbam3 = CBAM(512, reduction=16, kernel_size=7)
            self.cbam4 = CBAM(1024, reduction=16, kernel_size=7)
            self.use_convnext = True
        else:
            self.backbone.fc = nn.Identity()
            self.cbam3 = CBAM(1024, reduction=16, kernel_size=7)
            self.cbam4 = CBAM(2048, reduction=16, kernel_size=7)
            self.use_convnext = False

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
        if self.use_convnext:
            # ConvNeXt features 是 nn.Sequential:
            # 0: stem, 1: stage1, 2: stage2, 3: stage3, 4-6: stage4
            # features = [0:stem, 1:downsample, 2:stage1, 3:downsample, 4:stage2, 5:downsample, 6:stage3]
            features = self.backbone.features
            x = features[0](x)  # stem
            x = features[1](x)  # stage 1
            x = features[2](x)  # stage 1 blocks
            x = features[3](x)  # downsample
            x = features[4](x)  # stage 2 blocks
            x = features[5](x)  # downsample
            x = self.cbam3(x)   # CBAM on stage 3 input
            x = features[6](x)  # stage 3 blocks
            x = features[7](x)  # stage 4 (no downsample before last)
            # 注意: ConvNeXt features 布局是 [stem, down1, blocks1, down2, blocks2, down3, blocks3, blocks4]
            # 实际上是 8 个子模块，参考 torchvision 源码
            x = self.cbam4(x)
            x = self.backbone.avgpool(x)  # adaptive avg pool
            x = x.flatten(1)
        else:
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
            x = torch.flatten(x, 1)
        return x

    def forward(self, x, return_features=False):
        features = self.forward_features(x)
        logits = self.classifier(features)
        if return_features:
            proj = self.projection_head(features)
            return logits, features, proj
        return logits


# ============================================================================
# 第三部分: 数据集 & 增强
# ============================================================================

class HeartUltrasound3ClassDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        self.class_to_idx = {'normal717': 0, 'simple718': 1, 'complex702': 2}
        self._load_dataset()

    def _load_dataset(self):
        for class_name in ['normal717', 'simple718', 'complex702']:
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


def get_transforms(img_size=448, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_tta_transforms(img_size=448):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return [
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 32, img_size + 32)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size + 64, img_size + 64)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), norm]),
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
# 第四部分: 损失函数 & 工具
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


class SupConLossFixed(nn.Module):
    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        device = features.device
        bs = features.shape[0]
        
        # ⭐ 关键修复 1: batch 太小直接 skip
        if bs < 4:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # ⭐ 关键修复 2: 强制 fp32 计算避免数值溢出
        features = features.float()
        features = F.normalize(features, dim=1)
        
        sim = torch.matmul(features, features.T) / self.temperature
        # ⭐ 关键修复 3: 数值稳定性
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()
        
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = 1.0 - torch.eye(bs, device=device)
        mask = mask * logits_mask
        
        # ⭐ 关键修复 4: 检查是否有正样本对，没有则返回0
        if mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        exp_logits = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        
        # 每行的有效正样本数
        pos_per_row = mask.sum(1)
        mean_log_prob = (mask * log_prob).sum(1) / torch.clamp(pos_per_row, min=1.0)
        
        # ⭐ 关键修复 5: 只对有正样本对的样本计算 loss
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


def mixup_data(x, y, alpha=0.4):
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
# 第五部分: 训练 & 评估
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

        optimizer.zero_grad()
        use_mix = False

        with torch.amp.autocast('cuda', enabled=(scaler is not None)):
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

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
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
    except:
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

def gather_tensor_ddp(tensor):
    """DDP 安全的 tensor 聚合 (所有卡的结果拼到 rank 0)"""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    
    world_size = dist.get_world_size()
    local_size = torch.tensor([tensor.size(0)], device=tensor.device)
    sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(sizes, local_size)
    max_size = max(s.item() for s in sizes)
    
    if tensor.size(0) < max_size:
        pad_shape = [max_size - tensor.size(0)] + list(tensor.shape[1:])
        tensor = torch.cat([tensor, torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)])
    
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    
    result = []
    for i, t in enumerate(gathered):
        result.append(t[:sizes[i].item()])
    return torch.cat(result, dim=0)

def gather_object_ddp(obj_list):
    """安全地在 DDP 下聚合非张量对象 (如 patient_id 字符串)"""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return obj_list
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, obj_list)
    result = []
    for g in gathered:
        result.extend(g)
    return result

@torch.no_grad()
def evaluate_model(model, dataloader, device):
    """DDP 安全的验证集评估过程"""
    model.eval()
    local_labels, local_probs, local_pids = [], [], []

    for batch in dataloader:
        images, labels = batch[0].to(device), batch[1].to(device)
        patient_ids = batch[2] if len(batch) > 2 else [None] * len(labels)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        
        local_labels.append(labels)
        local_probs.append(probs)
        local_pids.extend(patient_ids)

    if len(local_labels) > 0:
        local_labels = torch.cat(local_labels)
        local_probs = torch.cat(local_probs)
    else:
        local_labels = torch.empty(0, dtype=torch.long, device=device)
        local_probs = torch.empty(0, 3, dtype=torch.float32, device=device)

    # 跨卡同步聚合数据
    global_labels = gather_tensor_ddp(local_labels).cpu().numpy()
    global_probs = gather_tensor_ddp(local_probs).cpu().numpy()
    global_pids = gather_object_ddp(local_pids)

    # ⭐ 只有主卡 (Rank 0) 返回聚合后的计算指标，其他卡返回 None
    if not dist.is_initialized() or dist.get_rank() == 0:
        global_preds = global_probs.argmax(axis=1)
        return compute_metrics(
            global_labels, global_preds,
            global_probs, global_pids)
    return None

@torch.no_grad()
def evaluate_model_tta(model, dataset, device, tta_transforms, batch_size=2, num_workers=0):
    model.eval()
    tta_dataset = TTADataset(dataset, tta_transforms)
    loader = DataLoader(tta_dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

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
def get_ensemble_probs_tta(models, dataset, device, tta_transforms, batch_size=2, num_workers=0):
    """多模型集成: 每个模型做 TTA，然后平均所有模型的概率"""
    all_model_probs = []

    for i, model in enumerate(models):
        model.eval()
        print(f"  集成模型 {i+1}/{len(models)} TTA 推理...", flush=True)
        tta_dataset = TTADataset(dataset, tta_transforms)
        loader = DataLoader(tta_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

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

    # 平均所有模型的概率
    ensemble_probs = np.mean(all_model_probs, axis=0)
    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    labels = np.array(model_labels)

    return labels, ensemble_probs, ensemble_preds, model_pids, all_model_probs


# ============================================================================
# 第六部分: 病人级决策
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
    except:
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


def search_best_strategy(labels, probs, patient_ids, log_fn, dataset_name='验证集'):
    log_fn(f"\n{'='*80}")
    log_fn(f"🔍 在{dataset_name}上搜索最佳病人级决策策略")
    log_fn(f"{'='*80}")

    strategies = ['mean', 'confidence_weighted', 'top_k', 'median',
                  'trimmed_mean', 'softmax_weighted', 'top_k_per_class',
                  'max_voting', 'geometric_mean']

    biases = [
        None,
        [1.0, 1.1, 1.0], [1.0, 1.2, 1.0], [1.0, 1.3, 1.0],
        [1.0, 1.4, 1.0], [1.0, 1.5, 1.0],
        [1.0, 1.3, 0.9], [1.0, 1.5, 0.9],
        [0.9, 1.3, 1.0], [0.9, 1.5, 0.9],
        [1.0, 1.2, 0.9], [0.95, 1.2, 1.0],
        [0.9, 1.2, 1.0], [0.85, 1.3, 1.0],
        [0.85, 1.4, 0.95], [0.8, 1.5, 1.0],
        [1.0, 1.8, 0.7], [1.0, 2.0, 0.8],
        [0.9, 1.1, 1.1], [0.85, 1.2, 1.1],
    ]

    def _evaluate_all(sub_labels, sub_probs, sub_pids):
        res = []
        for s in strategies:
            for b in biases:
                pm = patient_level_with_strategy(
                    sub_labels, sub_probs, sub_pids, strategy=s, class_bias=b)
                comp = pm['f1'] * 0.6 + min(pm['per_class_recall']) * 0.4
                res.append({
                    'strategy': s, 'bias': b, 'f1': pm['f1'], 
                    'composite': comp, 'acc': pm['acc'], 'auc': pm['auc'],
                    'normal_r': pm['per_class_recall'][0],
                    'simple_r': pm['per_class_recall'][1],
                    'complex_r': pm['per_class_recall'][2],
                    'min_recall': min(pm['per_class_recall'])
                })
        res.sort(key=lambda x: x['composite'], reverse=True)
        return res

    # 1. 验证集：使用 Nested CV 策略 (5折) 避免过拟合 (P-hacking)
    if '验证' in dataset_name:
        log_fn("  🔁 使用 5-Fold Nested CV 选择策略以防止过拟合 (P-hacking)...")
        unique_pids = list(set(patient_ids))
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        best_combos = []
        
        labels_arr = np.array(labels)
        probs_arr = np.array(probs)
        pids_arr = np.array(patient_ids)
        
        for fold, (tr_idx, va_idx) in enumerate(kf.split(unique_pids)):
            va_pids_set = set([unique_pids[i] for i in va_idx])
            mask = np.array([p in va_pids_set for p in pids_arr])
            
            if mask.sum() == 0:
                continue
                
            sub_labels = labels_arr[mask]
            sub_probs = probs_arr[mask]
            sub_pids = pids_arr[mask].tolist()
            
            fold_results = _evaluate_all(sub_labels, sub_probs, sub_pids)
            best_s = fold_results[0]
            best_combos.append((best_s['strategy'], str(best_s['bias'])))
            
        counter = Counter(best_combos)
        most_common = counter.most_common(1)[0][0]
        count = counter[most_common]
        
        best_strategy_name = most_common[0]
        best_bias_val = eval(most_common[1])
        
        log_fn(f"\n  🎯 Nested CV 选定泛化最佳策略 (出现 {count}/5 折): {best_strategy_name}, bias={best_bias_val}")
        
        # 重新在此验证集全局上估算被选策略的表现 (供打印)
        best_pm = patient_level_with_strategy(labels, probs, patient_ids, strategy=best_strategy_name, class_bias=best_bias_val)
        best = {
            'strategy': best_strategy_name, 
            'bias': best_bias_val,
            'f1': best_pm['f1'], 'acc': best_pm['acc'], 'auc': best_pm['auc'],
            'normal_r': best_pm['per_class_recall'][0],
            'simple_r': best_pm['per_class_recall'][1],
            'complex_r': best_pm['per_class_recall'][2]
        }
        return best, []

    # 2. 测试集 (Oracle)：输出 Top 组合仅供极限比较，不影响测试公正性
    else:
        results = _evaluate_all(labels, probs, patient_ids)
        log_fn(f"\n  📊 Top 15 配置 (按复合得分):")
        log_fn(f"  {'Strategy':<22} {'Bias':<28} {'F1':>6} {'Acc':>6} {'AUC':>6} {'NorR':>6} {'SimR':>6} {'ComR':>6}")
        log_fn(f"  {'-'*110}")
        for r in results[:15]:
            bias_str = str(r['bias']) if r['bias'] else 'None'
            log_fn(f"  {r['strategy']:<22} {bias_str:<28} {r['f1']:.4f} {r['acc']:.4f} {r['auc']:.4f} "
                   f"{r['normal_r']:.4f} {r['simple_r']:.4f} {r['complex_r']:.4f}")

        best = results[0]
        log_fn(f"\n  ✅ 最佳综合配置 (Oracle极限): {best['strategy']}, bias={best['bias']}")
        log_fn(f"    F1={best['f1']:.4f}, Acc={best['acc']:.4f}")
        log_fn(f"    Normal={best['normal_r']:.4f}, Simple={best['simple_r']:.4f}, Complex={best['complex_r']:.4f}")

        return best, results


# ============================================================================
# 第七部分: 打印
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
# 第八部分: 单模型训练函数
# ============================================================================

def train_single_model(model, train_loader, val_loader, config, device,
                       log_fn, model_name='model', save_dir='checkpoints', resume_path=None):
    """训练单个模型 (V8 原版参数)"""
    class_weights = torch.tensor(config['class_weights'], device=device)
    criterion = FocalLoss(alpha=class_weights, gamma=config['focal_gamma'],
                          label_smoothing=config['label_smoothing'])
    supcon_fn = SupConLossFixed(temperature=config['supcon_temperature']) if config['use_supcon'] else None
    # 混合精度: 降低约40%显存，防止OOM
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    base_lr = config['base_lr']

    # 分层学习率
    if hasattr(model, 'backbone') and hasattr(model.backbone, 'conv1'):
        # ResNet50 结构
        early_params = list(model.backbone.conv1.parameters()) + \
                       list(model.backbone.bn1.parameters()) + \
                       list(model.backbone.layer1.parameters()) + \
                       list(model.backbone.layer2.parameters())
        mid_params = list(model.backbone.layer3.parameters()) + \
                     list(model.backbone.layer4.parameters())
    elif hasattr(model, 'backbone') and hasattr(model.backbone, 'features'):
        # ConvNeXt 结构
        features = model.backbone.features
        early_params = list(features[0].parameters()) + \
                       list(features[1].parameters()) + \
                       list(features[2].parameters()) + \
                       list(features[3].parameters())
        mid_params = list(features[4].parameters()) + \
                     list(features[5].parameters()) + \
                     list(features[6].parameters()) + \
                     list(features[7].parameters())
    else:
        early_params = []
        mid_params = list(model.backbone.parameters())

    head_params = list(model.cbam3.parameters()) + list(model.cbam4.parameters()) + \
                  list(model.projection_head.parameters()) + list(model.classifier.parameters())
    early_ids = set(id(p) for p in early_params)
    mid_ids = set(id(p) for p in mid_params)
    head_params_clean = [p for p in head_params if id(p) not in early_ids and id(p) not in mid_ids]

    optimizer = optim.AdamW([
        {'params': early_params, 'lr': base_lr * 0.01},
        {'params': mid_params, 'lr': base_lr * 0.1},
        {'params': head_params_clean, 'lr': base_lr},
    ], weight_decay=config['weight_decay'])

    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=config['warmup_epochs'],
                                       total_epochs=config['num_epochs'], min_lr=1e-7)
    ema = EMA(model, decay=config['ema_decay'])

    best_val_f1 = 0.0
    patience_counter = 0
    start_epoch = 0
    best_path = os.path.join(save_dir, f'{model_name}_best.pth')

    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        start_epoch = ckpt['epoch']
        best_val_f1 = ckpt['best_f1']
        log_fn(f"  --> Resume from {resume_path}, epoch {start_epoch}, best F1 {best_val_f1:.4f}")
        for _ in range(start_epoch):
            scheduler.step()

    for epoch in range(start_epoch, config['num_epochs']):
        current_lr = scheduler.get_lr()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            ema=ema, use_augmix=config['use_augmix'],
            mixup_alpha=config['mixup_alpha'],
            supcon_loss_fn=supcon_fn, supcon_weight=config['supcon_weight'],
            scaler=scaler)

        scheduler.step()

        ema.apply_shadow()
        val_metrics = evaluate_model(model, val_loader, device)
        ema.restore()
        
        # 防止 DDP 下非主卡返回 None 导致解包崩溃
        if val_metrics is None:
            continue

        log_fn(f"\n  [{model_name}] Epoch {epoch+1}/{config['num_epochs']} (lr={current_lr:.2e})")
        log_fn(f"    训练 Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        log_fn(f"    验证 F1={val_metrics['f1']:.4f}, Acc={val_metrics['acc']:.4f}, AUC={val_metrics['auc_macro']:.4f}")
        log_fn(f"    Recall: N={val_metrics['per_class_recall'][0]:.3f}, "
               f"S={val_metrics['per_class_recall'][1]:.3f}, "
               f"C={val_metrics['per_class_recall'][2]:.3f}")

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
        else:
            patience_counter += 1

        if patience_counter >= config['early_stopping_patience']:
            log_fn(f"    🛑 Early stopping at epoch {epoch+1}")
            break

    # 加载最佳
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])
    log_fn(f"  ✓ [{model_name}] 最佳模型: Epoch {best_ckpt['epoch']}, F1={best_ckpt['best_f1']:.4f}")

    return model, best_val_f1


# ============================================================================
# 第九部分: 主函数
# ============================================================================

def main():
    timestamp = time.strftime('%Y%m%d_%H%M%S')

    config = {
        'data_dir': 'datasets/heart_split 2',
        'img_size': 448,
        'num_workers': 2,
        'batch_size': 4,
        'base_lr': 3e-5,
        'warmup_epochs': 5,
        'num_epochs': 60,  # 👈 恢复为 60 开启重新训练
        'weight_decay': 0.03,
        'label_smoothing': 0.1,
        'focal_gamma': 2.0,
        'class_weights': [1.0, 1.5, 2.0],
        'use_supcon': True,
        'supcon_weight': 0.15,
        'supcon_temperature': 0.07,
        'use_augmix': True,
        'mixup_alpha': 0.3,
        'ema_decay': 0.999,
        'early_stopping_patience': 50,  # 700例更大数据集需要更多耐心
        'use_tta': True,

        # V12 新增
        'n_ensemble_seeds': 3,           # 👈 训练 3 个 ResNet50
        'seeds': [42, 123, 2026],        # 随机种子
        'train_convnext': True,          # 是否训练 ConvNeXt

        'save_dir': f'checkpoints/heart_3class_v12_retrain_{timestamp}',  # 👈 自动生成新的带时间戳的干净文件夹
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    os.makedirs(config['save_dir'], exist_ok=True)
    log_file = f"train_log_3class_v12_{timestamp}.log"

    def log_print(msg):
        print(msg, flush=True)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    log_print("=" * 80)
    log_print("🏆 三分类 V12 — 多模型集成 + ConvNeXt Backbone")
    log_print("=" * 80)
    log_print(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_print(f"设备: {config['device']}")
    if config['device'] == 'cuda':
        log_print(f"GPU: {torch.cuda.get_device_name(0)}")
        log_print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log_print("")
    log_print("🔬 V12 策略:")
    log_print(f"  Phase A: 训练 {config['n_ensemble_seeds']} 个不同种子的 ResNet50 模型")
    log_print(f"  Phase B: 训练 1 个 ConvNeXt-Base 模型")
    log_print(f"  Phase C: 集成所有模型 + 最佳后处理策略")
    log_print("")
    log_print("  已有 V8 最佳模型将被复用 (seed 0)")
    log_print("=" * 80)

    device = torch.device(config['device'])

    # ========== 数据 ==========
    log_print("\n📂 加载数据...")
    train_transform = get_transforms(config['img_size'], is_train=True)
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
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'],
                              shuffle=False, num_workers=config['num_workers'], pin_memory=True)

    tta_transforms = get_tta_transforms(config['img_size'])
    all_models = []

    # ========== Phase A: 多种子 ResNet50 集成 ==========
    log_print("\n" + "🔵" * 40)
    log_print("Phase A: 多种子 ResNet50 集成训练")
    log_print("🔵" * 40)

    # 检查已有的 V8 checkpoint (已注释，强制不复用旧权重)
    v8_ckpt_path = None
    # for pattern in ['checkpoints/heart_3class_v8*/best_model.pth']:
    #     for path in sorted(glob.glob(pattern)):
    #         try:
    #             ckpt = torch.load(path, map_location='cpu', weights_only=False)
    #             if ckpt.get('best_f1', 0) > 0.6:
    #                 v8_ckpt_path = path
    #                 break
    #         except:
    #             pass
    #     if v8_ckpt_path:
    #         break

    for i, seed in enumerate(config['seeds'][:config['n_ensemble_seeds']]):
        log_print(f"\n{'='*60}")
        log_print(f"  ResNet50 模型 {i+1}/{config['n_ensemble_seeds']} (seed={seed})")
        log_print(f"{'='*60}")

        # 第一个模型尝试复用 V8 checkpoint (已注释，强制从零训练)
        # if i == 0 and v8_ckpt_path:
        #     log_print(f"  🔄 复用 V8 checkpoint: {v8_ckpt_path}")
        #     model = ResNet50Model(num_classes=3).to(device)
        #     ckpt = torch.load(v8_ckpt_path, map_location=device, weights_only=False)
        #     model.load_state_dict(ckpt['model_state_dict'])
        #     log_print(f"  ✅ 加载成功 (Epoch {ckpt.get('epoch', '?')}, F1={ckpt.get('best_f1', '?')})")
        # 
        #     # 验证
        #     val_metrics = evaluate_model(model, val_loader, device)
        #     log_print(f"  验证 F1={val_metrics['f1']:.4f}")
        # 
        #     if val_metrics['f1'] > 0.55:
        #         all_models.append(model)
        #         log_print(f"  ✅ 模型 {i+1} 就绪 (复用)")
        #         continue
        #     else:
        #         log_print(f"  ⚠️ 验证 F1 太低，重新训练")

        # 设置种子
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = ResNet50Model(num_classes=3).to(device)
        model, best_f1 = train_single_model(
            model, train_loader, val_loader, config, device,
            log_print, model_name=f'resnet50_seed{seed}',
            save_dir=config['save_dir'])
        all_models.append(model)
        log_print(f"  ✅ 模型 {i+1} 训练完成 (F1={best_f1:.4f})")

    # ========== Phase B: ConvNeXt-Base ==========
    if config['train_convnext']:
        log_print("\n" + "🟢" * 40)
        log_print("Phase B: ConvNeXt-Base 训练")
        log_print("🟢" * 40)

        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)

        convnext_model = ConvNeXtModel(num_classes=3).to(device)
        total_params = sum(p.numel() for p in convnext_model.parameters())
        log_print(f"  ConvNeXt 参数: {total_params:,}")

        # ConvNeXt 用稍低的学习率
        convnext_config = config.copy()
        convnext_config['base_lr'] = 3e-5  # 修复: 与500例保持一致，2e-5过低

        # 自动寻找是否已有 checkpoint
        resume_pth = os.path.join(config['save_dir'], 'convnext_base_best.pth')
        if not os.path.exists(resume_pth):
            resume_pth = None

        convnext_model, convnext_f1 = train_single_model(
            convnext_model, train_loader, val_loader, convnext_config, device,
            log_print, model_name='convnext_base',
            save_dir=config['save_dir'],
            resume_path=resume_pth)
        all_models.append(convnext_model)
        log_print(f"  ✅ ConvNeXt 训练完成 (F1={convnext_f1:.4f})")

    # ========== Phase C: 集成评估 ==========
    log_print("\n" + "🏆" * 40)
    log_print("Phase C: 集成评估 + 最佳后处理")
    log_print("🏆" * 40)

    n_models = len(all_models)
    log_print(f"\n  集成模型数: {n_models}")

    # 单模型 TTA 结果
    single_results = []
    for i, model in enumerate(all_models):
        log_print(f"\n  --- 单模型 {i+1} TTA 评估 ---")
        metrics = evaluate_model_tta(model, test_dataset, device, tta_transforms, batch_size=2, num_workers=0)
        print_metrics(metrics, f"模型 {i+1} TTA 帧级结果", log_print)

        pm = patient_level_with_strategy(
            metrics['all_labels'], metrics['all_probs'],
            metrics['all_patient_ids'], strategy='mean')
        log_print(f"  模型 {i+1} 病人级: F1={pm['f1']:.4f}, "
                  f"N={pm['per_class_recall'][0]:.3f}, "
                  f"S={pm['per_class_recall'][1]:.3f}, "
                  f"C={pm['per_class_recall'][2]:.3f}")
        single_results.append({'metrics': metrics, 'patient': pm})

    # 集成 TTA
    log_print(f"\n  --- {n_models} 模型集成 TTA ---")
    ens_labels, ens_probs, ens_preds, ens_pids, all_model_probs = \
        get_ensemble_probs_tta(all_models, test_dataset, device, tta_transforms, batch_size=2, num_workers=0)

    ens_metrics = compute_metrics(ens_labels, ens_preds, ens_probs, ens_pids)
    print_metrics(ens_metrics, f"集成 ({n_models} 模型) TTA 帧级结果", log_print)

    # 集成病人级默认
    pm_ens_default = patient_level_with_strategy(
        ens_labels, ens_probs, ens_pids, strategy='mean')
    print_patient_metrics(pm_ens_default, "集成 病人级 (mean, 无偏置)", log_print)

    # 验证集搜索最佳策略
    log_print("\n  --- 验证集策略搜索 ---")
    val_ens_labels, val_ens_probs, _, val_ens_pids, _ = \
        get_ensemble_probs_tta(all_models, val_dataset, device, tta_transforms, batch_size=2, num_workers=0)

    best_val_strategy, _ = search_best_strategy(
        val_ens_labels, val_ens_probs, val_ens_pids, log_print, dataset_name='验证集(集成)')

    # 测试集用最佳策略
    pm_ens_best = patient_level_with_strategy(
        ens_labels, ens_probs, ens_pids,
        strategy=best_val_strategy['strategy'],
        class_bias=best_val_strategy['bias'])
    print_patient_metrics(pm_ens_best,
        f"集成 病人级 最佳策略 ({best_val_strategy['strategy']}, bias={best_val_strategy['bias']})",
        log_print)

    # 测试集 Oracle
    best_test_oracle, _ = search_best_strategy(
        ens_labels, ens_probs, ens_pids, log_print, dataset_name='测试集(Oracle)')

    # ========== 总结 ==========
    log_print("\n" + "🏆" * 40)
    log_print("V12 最终结果总结")
    log_print("🏆" * 40)

    log_print(f"\n  📊 全部结果对比:")
    log_print(f"  {'方案':<45} {'PatF1':>7} {'PatAcc':>7} {'NorR':>7} {'SimR':>7} {'ComR':>7}")
    log_print(f"  {'-'*90}")
    log_print(f"  {'V8 基线 (历史)':<45} {'0.719':>7} {'71.9%':>7} {'80.2%':>7} {'54.9%':>7} {'81.0%':>7}")
    log_print(f"  {'V11 top_k+bias (上次最佳)':<45} {'0.739':>7} {'73.9%':>7} {'79.2%':>7} {'57.8%':>7} {'85.0%':>7}")

    for i, sr in enumerate(single_results):
        pm = sr['patient']
        log_print(f"  {'模型'+str(i+1)+' 单独(mean)':<45} {pm['f1']:.4f}  {pm['acc']*100:.1f}%  "
                  f"{pm['per_class_recall'][0]*100:.1f}%  "
                  f"{pm['per_class_recall'][1]*100:.1f}%  "
                  f"{pm['per_class_recall'][2]*100:.1f}%")

    log_print(f"  {'集成(mean,无偏置)':<45} {pm_ens_default['f1']:.4f}  {pm_ens_default['acc']*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][0]*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][1]*100:.1f}%  "
              f"{pm_ens_default['per_class_recall'][2]*100:.1f}%")
    log_print(f"  {'集成+最佳策略(验证选)':<45} {pm_ens_best['f1']:.4f}  {pm_ens_best['acc']*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][0]*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][1]*100:.1f}%  "
              f"{pm_ens_best['per_class_recall'][2]*100:.1f}%")

    f1_diff = pm_ens_best['f1'] - 0.739
    log_print(f"\n  {'📈' if f1_diff > 0 else '📉'} 相对 V11 最佳: F1 {f1_diff:+.4f}")

    log_print(f"\n  📁 Oracle: {best_test_oracle['strategy']}, bias={best_test_oracle['bias']}, "
              f"F1={best_test_oracle['f1']:.4f}")

    # 保存
    final_results = {
        'version': 'v12',
        'timestamp': timestamp,
        'n_models': n_models,
        'single_models': [{'f1': sr['patient']['f1'],
                            'per_class_recall': sr['patient']['per_class_recall']}
                           for sr in single_results],
        'ensemble_frame_f1': float(ens_metrics['f1']),
        'ensemble_frame_auc': float(ens_metrics['auc_macro']),
        'ensemble_patient_default_f1': pm_ens_default['f1'],
        'ensemble_patient_best_f1': pm_ens_best['f1'],
        'best_strategy': best_val_strategy['strategy'],
        'best_bias': best_val_strategy['bias'],
    }

    with open(os.path.join(config['save_dir'], 'test_results.json'), 'w') as f:
        json.dump(final_results, f, indent=4, default=str)

    np.savez(os.path.join(config['save_dir'], 'test_predictions.npz'),
             true_labels=ens_labels,
             ensemble_probs=ens_probs,
             patient_ids=np.array(ens_pids, dtype=object))

    log_print("\n" + "=" * 80)
    log_print("✅ V12 实验完成!")
    log_print("=" * 80)


if __name__ == '__main__':
    main()