#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案1：回归标准CrossEntropyLoss优化训练
- 使用温和的类别权重 [1.4, 1.0] (abnormal权重提升)
- 添加标签平滑 label_smoothing=0.1
- 简化数据增强（轻微旋转5度）
- 降低学习率到 3e-5
- 增加L2正则化 weight_decay=0.01
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from tqdm import tqdm
import json
import time

# ==================== 数据集类 ====================
class DopplerHeartDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.labels = []
        
        self.class_to_idx = {'normal': 0, 'abnormal': 1}
        self.idx_to_class = {0: 'normal', 1: 'abnormal'}
        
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
                        img_path = os.path.join(patient_path, img_file)
                        self.samples.append(img_path)
                        self.labels.append(label)
        
        print(f"加载 {len(self.samples)} 个样本 (正常:{self.labels.count(0)}, 异常:{self.labels.count(1)})")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ==================== 通道注意力模块 ====================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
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

# ==================== 模型定义 ====================
class DopplerUSFMClassifier(nn.Module):
    def __init__(self, num_classes=2, usfm_weights_path=None, use_attention=True):
        super(DopplerUSFMClassifier, self).__init__()
        
        from torchvision.models import resnet50
        self.backbone = resnet50(weights=None)
        
        # 加载USFM预训练权重
        if usfm_weights_path and os.path.exists(usfm_weights_path):
            try:
                print(f"加载USFM预训练权重: {usfm_weights_path}")
                checkpoint = torch.load(usfm_weights_path, map_location='cpu')
                
                if isinstance(checkpoint, dict):
                    if 'model' in checkpoint:
                        state_dict = checkpoint['model']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    elif 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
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
                print("使用随机初始化")
        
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
        output = self.classifier(features)
        return output

# ==================== 数据增强（简化版）====================
def get_transforms(img_size=224, is_train=True):
    """简化的数据增强 - 避免破坏关键特征"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),  # 仅水平翻转
            transforms.RandomRotation(5),  # 降低到5度
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # 轻微色彩扰动
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# ==================== 训练函数 ====================
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='训练中', mininterval=30.0)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        current_acc = accuracy_score(all_labels, all_preds)
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{current_acc*100:.2f}%'
        }, refresh=False)
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc

# ==================== 验证函数 ====================
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='验证中', mininterval=30.0):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    metrics = {
        'loss': epoch_loss,
        'acc': epoch_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'confusion_matrix': cm
    }
    
    return metrics

# ==================== 主函数 ====================
def main():
    config = {
        'data_dir': 'datasets/heart_split',
        'usfm_weights': 'assets/FMweight/USFM_latest.pth',
        'batch_size': 16,
        'num_epochs': 100,
        'base_lr': 0.00003,  # 降低学习率
        'weight_decay': 0.01,  # 增加L2正则化
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler_optimized_v1.4',
        'early_stopping_patience': 15,
        'use_attention': True,
    }
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_file = f"train_log_optimized_v1.4_{timestamp}.log"
    
    print("="*70)
    print("🎯 方案A1：优化类别权重 [1.4, 1.0]")
    print("="*70)
    print(f"设备: {config['device']}")
    print(f"优化策略:")
    print(f"  ✓ CrossEntropyLoss + 类别权重 [1.4, 1.0] (abnormal权重提升)")
    print(f"  ✓ 标签平滑 label_smoothing=0.1")
    print(f"  ✓ 简化数据增强（仅水平翻转+5度旋转）")
    print(f"  ✓ 降低学习率: {config['base_lr']}")
    print(f"  ✓ L2正则化: weight_decay={config['weight_decay']}")
    print(f"目标: Sensitivity 75-80%, Specificity 65-70%")
    print("="*70)
    
    # 数据增强
    train_transform = get_transforms(config['img_size'], is_train=True)
    val_transform = get_transforms(config['img_size'], is_train=False)
    
    # 加载数据集
    print("\n加载数据集...")
    train_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'train'),
        transform=train_transform
    )
    val_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'val'),
        transform=val_transform
    )
    test_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'test'),
        transform=val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                             shuffle=True, num_workers=config['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'],
                           shuffle=False, num_workers=config['num_workers'], pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'],
                            shuffle=False, num_workers=config['num_workers'], pin_memory=True)
    
    # 创建模型
    device = torch.device(config['device'])
    model = DopplerUSFMClassifier(
        num_classes=2,
        usfm_weights_path=config['usfm_weights'],
        use_attention=config['use_attention']
    ).to(device)
    
    # 损失函数：标准CrossEntropyLoss + 温和权重 + 标签平滑
    class_weights = torch.tensor([1.4, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.1  # 添加标签平滑
    )
    
    print(f"\n📊 损失函数配置:")
    print(f"   CrossEntropyLoss")
    print(f"   类别权重: [1.2, 1.0]")
    print(f"   标签平滑: 0.1")
    
    # 优化器：增加weight_decay
    optimizer = optim.Adam([
        {'params': model.backbone.parameters(), 'lr': config['base_lr']},
        {'params': model.classifier.parameters(), 'lr': config['base_lr'] * 10}
    ], weight_decay=config['weight_decay'])
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # 训练历史
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'val_auc': [], 'val_sensitivity': [], 'val_specificity': []
    }
    
    best_val_f1 = 0.0
    patience_counter = 0
    
    # 训练循环
    print("\n开始训练...\n")
    for epoch in range(config['num_epochs']):
        print(f"Epoch {epoch+1}/{config['num_epochs']}")
        print("-" * 70)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_metrics['f1'])
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['acc'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_auc'].append(val_metrics['auc'])
        history['val_sensitivity'].append(val_metrics['sensitivity'])
        history['val_specificity'].append(val_metrics['specificity'])
        
        # 打印结果
        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"验证 - Acc: {val_metrics['acc']:.4f}, F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}")
        print(f"     Sens: {val_metrics['sensitivity']:.4f}, Spec: {val_metrics['specificity']:.4f}")
        print(f"混淆矩阵:\n{val_metrics['confusion_matrix']}")
        
        # 保存最佳模型
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_val_f1,
                'val_metrics': val_metrics,
                'config': config
            }, os.path.join(config['save_dir'], 'best_model.pth'))
            print(f"✓ 保存最佳模型 (F1: {best_val_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        print()
    
    # 保存历史
    with open(os.path.join(config['save_dir'], 'history.json'), 'w') as f:
        history_save = {k: [float(x) for x in v] for k, v in history.items()}
        json.dump(history_save, f, indent=4)
    
    # 测试集评估
    print("\n在测试集上评估...")
    checkpoint = torch.load(os.path.join(config['save_dir'], 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = validate(model, test_loader, criterion, device)
    
    print("\n" + "="*70)
    print("测试集最终结果 - 方案1 标准CrossEntropyLoss")
    print("="*70)
    print(f"Accuracy:    {test_metrics['acc']:.4f}")
    print(f"F1-Score:    {test_metrics['f1']:.4f}")
    print(f"Sensitivity: {test_metrics['sensitivity']:.4f} (abnormal检出率)")
    print(f"Specificity: {test_metrics['specificity']:.4f} (normal识别率)")
    print(f"AUC:         {test_metrics['auc']:.4f}")
    print(f"\n混淆矩阵:\n{test_metrics['confusion_matrix']}")
    print("="*70)
    
    # 目标完成度检查
    sens_ok = test_metrics['sensitivity'] >= 0.75 and test_metrics['sensitivity'] <= 0.80
    spec_ok = test_metrics['specificity'] >= 0.65 and test_metrics['specificity'] <= 0.70
    
    print(f"\n🎯 目标完成度:")
    print(f"   {'✅' if sens_ok else '⚠️'} Sensitivity {test_metrics['sensitivity']:.2%} {'达标' if sens_ok else '未达标'} (目标: 75-80%)")
    print(f"   {'✅' if spec_ok else '⚠️'} Specificity {test_metrics['specificity']:.2%} {'达标' if spec_ok else '未达标'} (目标: 65-70%)")
    
    # 保存测试结果
    test_results = {k: float(v) if not isinstance(v, np.ndarray) else v.tolist()
                   for k, v in test_metrics.items()}
    with open(os.path.join(config['save_dir'], 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\n✓ 训练日志: {log_file}")
    print(f"✓ 模型保存: {config['save_dir']}")

if __name__ == '__main__':
    main()