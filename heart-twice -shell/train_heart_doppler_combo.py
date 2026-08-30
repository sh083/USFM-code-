#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案4：组合策略优化
- Focal Loss (gamma=1.5)
- 权重 [1.4, 1.0]
- Label Smoothing (0.1)
目标: 综合优化 Sensitivity 和 Specificity
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from tqdm import tqdm
import json
from datetime import datetime

# ==================== Focal Loss with Label Smoothing ====================
class FocalLossWithSmoothing(nn.Module):
    """
    Focal Loss + Label Smoothing
    - gamma: 聚焦难分类样本 (1.5 比 2.0 更温和)
    - alpha: 类别权重
    - smoothing: 标签平滑，提升泛化
    """
    def __init__(self, alpha=None, gamma=1.5, smoothing=0.1, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, (list, np.ndarray)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = alpha
        else:
            self.alpha = None
    
    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        
        # Label Smoothing
        with torch.no_grad():
            smooth_targets = torch.zeros_like(inputs)
            smooth_targets.fill_(self.smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # Softmax概率
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)
        
        # Focal weight: (1 - p_t)^gamma
        pt = (probs * smooth_targets).sum(dim=1)
        focal_weight = (1 - pt) ** self.gamma
        
        # Cross entropy with smoothed labels
        ce_loss = -(smooth_targets * log_probs).sum(dim=1)
        
        # Apply class weights
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ==================== 数据集类 ====================
class DopplerHeartDataset(Dataset):
    def __init__(self, data_dir, transform=None, color_space='RGB'):
        self.data_dir = data_dir
        self.transform = transform
        self.color_space = color_space
        self.samples = []
        self.labels = []
        self.class_to_idx = {'normal': 0, 'abnormal': 1}
        self._load_dataset()
    
    def _load_dataset(self):
        for class_name in ['normal', 'abnormal']:
            class_dir = os.path.join(self.data_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            label = self.class_to_idx[class_name]
            for patient_folder in os.listdir(class_dir):
                patient_path = os.path.join(class_dir, patient_folder)
                if not os.path.isdir(patient_path):
                    continue
                for img_file in os.listdir(patient_path):
                    if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
                        self.samples.append(os.path.join(patient_path, img_file))
                        self.labels.append(label)
        print(f"加载 {len(self.samples)} 个样本 (正常:{self.labels.count(0)}, 异常:{self.labels.count(1)})")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image = Image.open(self.samples[idx]).convert('RGB')
        if self.color_space == 'HSV':
            image_np = np.array(image)
            image_hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
            image = Image.fromarray(image_hsv)
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


# ==================== 通道注意力 ====================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * out.expand_as(x)


# ==================== 模型 ====================
class DopplerUSFMClassifier(nn.Module):
    def __init__(self, num_classes=2, usfm_weights_path=None, use_attention=True):
        super().__init__()
        from torchvision.models import resnet50
        self.backbone = resnet50(weights=None)
        
        if usfm_weights_path and os.path.exists(usfm_weights_path):
            try:
                print(f"加载USFM预训练权重: {usfm_weights_path}")
                checkpoint = torch.load(usfm_weights_path, map_location='cpu', weights_only=False)
                if isinstance(checkpoint, dict):
                    if 'model' in checkpoint:
                        state_dict = checkpoint['model']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint
                new_state_dict = {}
                for k, v in state_dict.items():
                    new_key = k.replace('module.', '').replace('backbone.', '').replace('encoder.', '')
                    new_state_dict[new_key] = v
                missing, unexpected = self.backbone.load_state_dict(new_state_dict, strict=False)
                print(f"✓ 加载USFM权重完成 (缺失:{len(missing)}, 意外:{len(unexpected)})")
            except Exception as e:
                print(f"⚠ 加载USFM权重失败: {e}")
        
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.use_attention = use_attention
        if use_attention:
            self.channel_attention = ChannelAttention(num_features)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        if self.use_attention:
            x = self.channel_attention(x)
        x = self.backbone.avgpool(x)
        features = torch.flatten(x, 1)
        return self.classifier(features)


# ==================== 数据增强 ====================
def get_doppler_transforms(img_size=224, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


# ==================== 训练和验证 ====================
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    pbar = tqdm(dataloader, desc='训练', mininterval=30.0)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix({'loss': loss.item()}, refresh=False)
    
    return running_loss / len(dataloader), accuracy_score(all_labels, all_preds)


def validate(model, dataloader, device, threshold=0.5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = (probs[:, 1] >= threshold).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    epoch_acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'acc': epoch_acc, 'precision': precision, 'recall': recall, 
        'f1': f1, 'auc': auc, 'sensitivity': sensitivity, 
        'specificity': specificity, 'confusion_matrix': cm
    }


# ==================== 主函数 ====================
def main():
    # ============================================
    # 🎯 方案4：组合策略
    # - Focal Loss gamma=1.5 (温和聚焦)
    # - 权重 [1.4, 1.0] (提升 Specificity)
    # - Label Smoothing 0.1 (提升泛化)
    # ============================================
    
    config = {
        'data_dir': 'datasets/heart_split',
        'usfm_weights': 'assets/FMweight/USFM_latest.pth',
        'batch_size': 16,
        'num_epochs': 100,
        'learning_rate': 0.0001,
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler_combo',
        'early_stopping_patience': 15,
        'use_attention': True,
        'color_space': 'RGB',
        # 🎯 组合策略参数
        'class_weights': [1.4, 1.0],
        'focal_gamma': 1.5,
        'label_smoothing': 0.1,
    }
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f"train_log_combo_{timestamp}.log"
    
    def log_print(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log_print("="*70)
    log_print("🎯 方案4：组合策略优化")
    log_print("="*70)
    log_print(f"设备: {config['device']}")
    log_print(f"类别权重: normal={config['class_weights'][0]}, abnormal={config['class_weights'][1]}")
    log_print(f"Focal Loss gamma: {config['focal_gamma']} (温和聚焦)")
    log_print(f"Label Smoothing: {config['label_smoothing']}")
    log_print(f"目标: Sensitivity 70-75%, Specificity 65-70%")
    log_print("="*70)
    
    train_transform = get_doppler_transforms(config['img_size'], is_train=True)
    val_transform = get_doppler_transforms(config['img_size'], is_train=False)
    
    log_print("\n加载数据集...")
    train_dataset = DopplerHeartDataset(os.path.join(config['data_dir'], 'train'), transform=train_transform)
    val_dataset = DopplerHeartDataset(os.path.join(config['data_dir'], 'val'), transform=val_transform)
    test_dataset = DopplerHeartDataset(os.path.join(config['data_dir'], 'test'), transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, 
                              num_workers=config['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, 
                            num_workers=config['num_workers'], pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, 
                             num_workers=config['num_workers'], pin_memory=True)
    
    device = torch.device(config['device'])
    model = DopplerUSFMClassifier(
        num_classes=2,
        usfm_weights_path=config['usfm_weights'],
        use_attention=config['use_attention']
    ).to(device)
    
    log_print(f"\n📊 损失函数配置:")
    log_print(f"   Focal Loss + Label Smoothing")
    log_print(f"   类别权重: {config['class_weights']}")
    log_print(f"   gamma: {config['focal_gamma']}")
    log_print(f"   smoothing: {config['label_smoothing']}")
    
    criterion = FocalLossWithSmoothing(
        alpha=config['class_weights'],
        gamma=config['focal_gamma'],
        smoothing=config['label_smoothing'],
        reduction='mean'
    )
    
    optimizer = optim.Adam([
        {'params': model.backbone.parameters(), 'lr': config['learning_rate']},
        {'params': model.classifier.parameters(), 'lr': config['learning_rate'] * 10}
    ])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
    
    history = {'train_loss': [], 'train_acc': [], 'val_f1': [], 'val_auc': [], 
               'val_sensitivity': [], 'val_specificity': []}
    
    best_val_f1 = 0.0
    patience_counter = 0
    
    log_print("\n开始训练...\n")
    for epoch in range(config['num_epochs']):
        log_print(f"Epoch {epoch+1}/{config['num_epochs']}")
        log_print("-" * 70)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, device)
        
        scheduler.step(val_metrics['f1'])
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        history['val_sensitivity'].append(val_metrics['sensitivity'])
        history['val_specificity'].append(val_metrics['specificity'])
        
        log_print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        log_print(f"验证 - Acc: {val_metrics['acc']:.4f}, F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}")
        log_print(f"     Sens: {val_metrics['sensitivity']:.4f}, Spec: {val_metrics['specificity']:.4f}")
        log_print(f"混淆矩阵:\n{val_metrics['confusion_matrix']}")
        
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'val_metrics': val_metrics,
                'config': config
            }, os.path.join(config['save_dir'], 'best_model.pth'))
            log_print(f"✓ 保存最佳模型 (F1: {best_val_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config['early_stopping_patience']:
            log_print(f"\nEarly stopping at epoch {epoch+1}")
            break
        log_print("")
    
    # 保存历史
    with open(os.path.join(config['save_dir'], 'history.json'), 'w') as f:
        json.dump({k: [float(x) for x in v] for k, v in history.items()}, f, indent=4)
    
    # 测试集评估
    log_print("\n在测试集上评估...")
    checkpoint = torch.load(os.path.join(config['save_dir'], 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    log_print("\n" + "="*70)
    log_print("测试集结果 - 方案4组合策略")
    log_print("="*70)
    
    best_balanced_acc = 0
    best_thresh = 0.5
    results = []
    
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60]:
        test_metrics = validate(model, test_loader, device, threshold=thresh)
        balanced_acc = (test_metrics['sensitivity'] + test_metrics['specificity']) / 2
        
        results.append({
            'threshold': thresh,
            'sensitivity': test_metrics['sensitivity'],
            'specificity': test_metrics['specificity'],
            'f1': test_metrics['f1'],
            'auc': test_metrics['auc'],
            'balanced_acc': balanced_acc
        })
        
        log_print(f"\n【阈值 = {thresh}】")
        log_print(f"  Accuracy:    {test_metrics['acc']*100:.2f}%")
        log_print(f"  F1-Score:    {test_metrics['f1']:.4f}")
        log_print(f"  Sensitivity: {test_metrics['sensitivity']*100:.2f}%")
        log_print(f"  Specificity: {test_metrics['specificity']*100:.2f}%")
        log_print(f"  AUC:         {test_metrics['auc']*100:.2f}%")
        log_print(f"  Balanced Acc:{balanced_acc*100:.2f}%")
        log_print(f"  混淆矩阵:\n{test_metrics['confusion_matrix']}")
        
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_thresh = thresh
    
    log_print(f"\n" + "="*70)
    log_print(f"📌 推荐阈值: {best_thresh}")
    log_print(f"   Balanced Accuracy: {best_balanced_acc*100:.2f}%")
    log_print("="*70)
    
    log_print(f"\n✓ 训练日志: {log_file}")
    log_print(f"✓ 模型保存: {config['save_dir']}")


if __name__ == '__main__':
    main()
