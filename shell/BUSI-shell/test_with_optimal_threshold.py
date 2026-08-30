#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用优化阈值(0.55)在测试集上评估模型
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset
import cv2

# ========== 数据集类 ==========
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
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]

# ========== 模型类 ==========
import torch.nn as nn
from torchvision.models import resnet50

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

class DopplerUSFMClassifier(nn.Module):
    def __init__(self, num_classes=2, use_attention=True):
        super().__init__()
        self.backbone = resnet50(weights=None)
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

def evaluate_with_threshold(model, dataloader, device, threshold=0.5):
    """使用指定阈值评估"""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f'评估(阈值={threshold})'):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = (probs[:, 1] >= threshold).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)
    
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'accuracy': acc, 'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc,
        'sensitivity': sensitivity, 'specificity': specificity,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'cm': cm
    }

def main():
    print("="*70)
    print("使用优化阈值评估测试集")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 加载模型
    model = DopplerUSFMClassifier(num_classes=2, use_attention=True).to(device)
    checkpoint = torch.load('checkpoints/heart_doppler/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载完成")
    
    # 加载测试集
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_dataset = DopplerHeartDataset('datasets/heart_split/test', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # 对比评估
    print("\n" + "="*70)
    print("阈值对比")
    print("="*70)
    
    for thresh in [0.5, 0.55]:
        m = evaluate_with_threshold(model, test_loader, device, threshold=thresh)
        print(f"\n【阈值 = {thresh}】")
        print(f"  Accuracy:    {m['accuracy']:.4f}")
        print(f"  F1-Score:    {m['f1']:.4f}")
        print(f"  Sensitivity: {m['sensitivity']:.4f}")
        print(f"  Specificity: {m['specificity']:.4f}")
        print(f"  AUC:         {m['auc']:.4f}")
        print(f"  漏诊: {m['fn']} 例, 误报: {m['fp']} 例")
        print(f"  混淆矩阵:\n{m['cm']}")
    
    print("\n" + "="*70)
    print("✓ 评估完成!")
    print("="*70)

if __name__ == '__main__':
    main()
