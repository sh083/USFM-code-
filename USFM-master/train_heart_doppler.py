#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
针对多普勒彩色血流图像优化的胎儿先心病分类
- 保留彩色信息（不转灰度）
- 针对血流特征的数据增强
- 专门的颜色空间处理
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

# ==================== 数据集类（多普勒优化版）====================
class DopplerHeartDataset(Dataset):
    """
    多普勒超声数据集
    - 保留完整的彩色信息
    - 支持多种颜色空间（RGB, HSV等）
    """
    def __init__(self, data_dir, transform=None, color_space='RGB'):
        self.data_dir = data_dir
        self.transform = transform
        self.color_space = color_space
        self.samples = []
        self.labels = []
        
        self.class_to_idx = {'normal': 0, 'abnormal': 1}
        self.idx_to_class = {0: 'normal', 1: 'abnormal'}
        
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集"""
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
        
        # 读取彩色图像
        image = Image.open(img_path).convert('RGB')
        
        # 可选：转换到其他颜色空间（HSV对彩色血流更敏感）
        if self.color_space == 'HSV':
            image_np = np.array(image)
            image_hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
            image = Image.fromarray(image_hsv)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ==================== 多通道注意力模块 ====================
class ChannelAttention(nn.Module):
    """通道注意力机制 - 用于增强彩色血流特征"""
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

# ==================== 模型定义（多普勒优化版）====================
class DopplerUSFMClassifier(nn.Module):
    """
    针对多普勒彩色血流优化的分类器
    - 使用通道注意力增强彩色特征
    - 支持USFM预训练权重
    """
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
                
                # 尝试加载权重
                new_state_dict = {}
                for k, v in state_dict.items():
                    new_key = k.replace('module.', '').replace('backbone.', '').replace('encoder.', '')
                    new_state_dict[new_key] = v
                
                missing, unexpected = self.backbone.load_state_dict(new_state_dict, strict=False)
                print(f"✓ 加载USFM权重完成 (缺失:{len(missing)}, 意外:{len(unexpected)})")
                
            except Exception as e:
                print(f"⚠ 加载USFM权重失败: {e}")
                print("使用随机初始化")
        
        # 获取特征维度
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # 添加通道注意力（增强彩色血流特征）
        self.use_attention = use_attention
        if use_attention:
            self.channel_attention = ChannelAttention(num_features)
        
        # 分类头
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
        # 提取特征
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        # 应用通道注意力
        if self.use_attention:
            x = self.channel_attention(x)
        
        # 全局平均池化
        x = self.backbone.avgpool(x)
        features = torch.flatten(x, 1)
        
        # 分类
        output = self.classifier(features)
        return output

# ==================== 数据增强（针对多普勒图像）====================
def get_doppler_transforms(img_size=224, is_train=True):
    """
    针对多普勒彩色血流图像的数据增强
    - 保留彩色信息
    - 避免过度的颜色变换（保持血流颜色）
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            # 轻微旋转（心脏视图可能有不同角度）
            transforms.RandomRotation(10),
            # 轻微的亮度和对比度调整（不要太强以保持血流颜色）
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            # 随机仿射变换
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            # 标准化（ImageNet均值和标准差）
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

# ==================== 训练和验证函数 ====================
def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc='训练', mininterval=30.0)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        # 使用自定义阈值进行预测
        preds = (probs[:, 1] >= threshold).long()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()}, refresh=False)
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device, threshold=0.5):
    """
    验证函数
    threshold: 决策阈值，默认0.5，推荐0.55
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='验证', mininterval=30.0)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            probs = torch.softmax(outputs, dim=1)
            # 使用自定义阈值进行预测
            preds = (probs[:, 1] >= threshold).long()
            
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
        'learning_rate': 0.0001,
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler',
        'early_stopping_patience': 15,
        'use_attention': True,  # 使用通道注意力增强彩色特征
        'color_space': 'RGB'  # 可选: 'RGB' 或 'HSV'
    }
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    print("="*70)
    print("胎儿先心病多普勒彩色血流分类训练")
    print("="*70)
    print(f"设备: {config['device']}")
    print(f"USFM权重: {config['usfm_weights']}")
    print(f"通道注意力: {'启用' if config['use_attention'] else '禁用'}")
    print(f"颜色空间: {config['color_space']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"学习率: {config['learning_rate']}")
    print("="*70)
    
    # 数据增强
    train_transform = get_doppler_transforms(config['img_size'], is_train=True)
    val_transform = get_doppler_transforms(config['img_size'], is_train=False)
    
    # 加载数据集
    print("\n加载数据集...")
    train_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'train'),
        transform=train_transform,
        color_space=config['color_space']
    )
    val_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'val'),
        transform=val_transform,
        color_space=config['color_space']
    )
    test_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'test'),
        transform=val_transform,
        color_space=config['color_space']
    )
    
    # 数据加载器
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
    
    # 损失函数和优化器
    # 类别权重: abnormal权重更高，提升特异性（abnormal识别率）
    # abnormal(标签0)=1.5, normal(标签1)=1.0
    class_weights = torch.tensor([1.5, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam([
        {'params': model.backbone.parameters(), 'lr': config['learning_rate']},
        {'params': model.classifier.parameters(), 'lr': config['learning_rate'] * 10}
    ])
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
        for key in history.keys():
            if key.startswith('train_'):
                if key == 'train_loss':
                    history[key].append(train_loss)
                elif key == 'train_acc':
                    history[key].append(train_acc)
            else:
                metric_name = key.replace('val_', '')
                history[key].append(val_metrics[metric_name])
        
        # 打印结果
        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"验证 - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}")
        print(f"     敏感性: {val_metrics['sensitivity']:.4f}, 特异性: {val_metrics['specificity']:.4f}")
        print(f"混淆矩阵:\n{val_metrics['confusion_matrix']}")
        
        # 保存最佳模型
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
    # 使用优化阈值0.55评估测试集
    test_metrics = validate(model, test_loader, criterion, device, threshold=0.55)
    print(f"使用优化阈值: 0.55")
    
    print("\n" + "="*70)
    print("测试集最终结果:")
    print("="*70)
    print(f"Accuracy:    {test_metrics['acc']:.4f}")
    print(f"Precision:   {test_metrics['precision']:.4f}")
    print(f"Recall:      {test_metrics['recall']:.4f}")
    print(f"F1-Score:    {test_metrics['f1']:.4f}")
    print(f"AUC:         {test_metrics['auc']:.4f}")
    print(f"Sensitivity: {test_metrics['sensitivity']:.4f}")
    print(f"Specificity: {test_metrics['specificity']:.4f}")
    print(f"\n混淆矩阵:\n{test_metrics['confusion_matrix']}")
    print("="*70)
    
    # 保存测试结果
    test_results = {k: float(v) if not isinstance(v, np.ndarray) else v.tolist() 
                   for k, v in test_metrics.items()}
    with open(os.path.join(config['save_dir'], 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\n✓ 所有结果已保存到: {config['save_dir']}")

if __name__ == '__main__':
    main()
