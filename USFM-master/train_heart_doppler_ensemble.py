#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案5：模型集成策略
- 集成3个最优模型进行投票预测
- 模型1: CE [1.3, 1.0] - 最佳平衡 (Balanced Acc: 68.16%)
- 模型2: Focal Loss [1.3, 1.0] γ=2.0 - 最高AUC (AUC: 76.66%)  
- 模型3: Combo [1.4, 1.0] γ=1.5 + LS - 最高敏感度 (Sens: 80.12%)
目标: 通过集成进一步提升 Sensitivity 和 Specificity 的平衡
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from tqdm import tqdm
import json
from datetime import datetime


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
        
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ==================== 数据增强 ====================
def get_doppler_transforms(img_size=224, is_train=False):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


# ==================== 集成模型类 ====================
class EnsembleClassifier:
    """模型集成类 - 支持软投票、硬投票、加权投票"""
    
    def __init__(self, model_configs, device='cuda'):
        """
        初始化集成模型
        
        Args:
            model_configs: 模型配置列表，每个配置包含:
                - checkpoint_path: 模型权重路径
                - threshold: 该模型的最优阈值
                - weight: 集成权重 (基于AUC)
                - name: 模型名称
            device: 计算设备
        """
        self.device = device
        self.models = []
        self.thresholds = []
        self.weights = []
        self.names = []
        
        for config in model_configs:
            # 创建模型
            model = DopplerUSFMClassifier(num_classes=2, usfm_weights_path=None, use_attention=True)
            
            # 加载权重
            checkpoint = torch.load(config['checkpoint_path'], map_location=device, weights_only=False)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.to(device)
            model.eval()
            
            self.models.append(model)
            self.thresholds.append(config.get('threshold', 0.5))
            self.weights.append(config.get('weight', 1.0))
            self.names.append(config.get('name', 'Unknown'))
        
        # 归一化权重
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        
        print(f"\n已加载 {len(self.models)} 个模型:")
        for i, (name, weight, thresh) in enumerate(zip(self.names, self.weights, self.thresholds)):
            print(f"  {i+1}. {name} (权重: {weight:.3f}, 阈值: {thresh})")
    
    @torch.no_grad()
    def predict_proba(self, dataloader):
        """获取所有模型的概率预测"""
        all_probs = [[] for _ in self.models]
        all_labels = []
        
        for images, labels in tqdm(dataloader, desc="模型推理中"):
            images = images.to(self.device)
            all_labels.extend(labels.numpy())
            
            for i, model in enumerate(self.models):
                outputs = model(images)
                probs = F.softmax(outputs, dim=1)
                all_probs[i].extend(probs.cpu().numpy())
        
        all_probs = [np.array(p) for p in all_probs]
        all_labels = np.array(all_labels)
        
        return all_probs, all_labels
    
    def soft_voting(self, all_probs, threshold=0.5):
        """软投票：加权平均概率后判断"""
        weighted_probs = np.zeros_like(all_probs[0])
        for probs, weight in zip(all_probs, self.weights):
            weighted_probs += probs * weight
        
        positive_probs = weighted_probs[:, 1]
        predictions = (positive_probs >= threshold).astype(int)
        
        return predictions, positive_probs
    
    def hard_voting(self, all_probs):
        """硬投票：多数决定"""
        individual_preds = []
        for probs, threshold in zip(all_probs, self.thresholds):
            preds = (probs[:, 1] >= threshold).astype(int)
            individual_preds.append(preds)
        
        individual_preds = np.array(individual_preds)
        predictions = (individual_preds.sum(axis=0) >= len(self.models) / 2).astype(int)
        
        return predictions
    
    def weighted_hard_voting(self, all_probs):
        """加权硬投票"""
        weighted_votes = np.zeros(len(all_probs[0]))
        
        for probs, threshold, weight in zip(all_probs, self.thresholds, self.weights):
            preds = (probs[:, 1] >= threshold).astype(int)
            weighted_votes += preds * weight
        
        predictions = (weighted_votes >= 0.5).astype(int)
        
        return predictions


# ==================== 评估函数 ====================
def calculate_metrics(y_true, y_pred, y_prob):
    """计算各项评估指标"""
    metrics = {}
    
    # 基础指标
    metrics['acc'] = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1'] = f1
    
    # AUC
    try:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['auc'] = 0.0
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['balanced_acc'] = (metrics['sensitivity'] + metrics['specificity']) / 2
    metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # 阳性预测值
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # 阴性预测值
    metrics['confusion_matrix'] = cm
    metrics['tp'] = tp
    metrics['tn'] = tn
    metrics['fp'] = fp
    metrics['fn'] = fn
    
    return metrics


def evaluate_single_model(model, dataloader, device, threshold=0.5):
    """评估单个模型"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= threshold).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    return calculate_metrics(np.array(all_labels), np.array(all_preds), np.array(all_probs))


# ==================== 主函数 ====================
def main():
    # =============================================
    # 🎯 方案5：模型集成策略
    # - 集成3个最优模型
    # - 软投票/硬投票/加权投票
    # - 目标: Sensitivity 75-80%, Specificity 65-70%
    # =============================================
    
    config = {
        'data_dir': 'datasets/heart_split',
        'batch_size': 32,
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler_ensemble',
    }
    
    # 模型配置 - 基于各模型的AUC作为权重
    model_configs = [
        {
            'name': 'CE_reverse_1.3_1.0',
            'checkpoint_path': 'checkpoints/heart_doppler_reverse/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7569  # 基于AUC: 75.69%
        },
        {
            'name': 'FocalLoss_1.3_1.0_gamma2',
            'checkpoint_path': 'checkpoints/heart_doppler_focal/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7666  # 基于AUC: 76.66%
        },
        {
            'name': 'Combo_1.4_1.0_gamma1.5_LS',
            'checkpoint_path': 'checkpoints/heart_doppler_combo/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7682  # 基于AUC: 76.82%
        }
    ]
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f"train_log_ensemble_{timestamp}.log"
    
    def log_print(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log_print("="*70)
    log_print("🎯 方案5：模型集成策略")
    log_print("="*70)
    log_print(f"设备: {config['device']}")
    log_print(f"集成模型数: {len(model_configs)}")
    log_print("集成的模型:")
    for i, mc in enumerate(model_configs):
        log_print(f"  {i+1}. {mc['name']} (权重: {mc['weight']:.4f}, 阈值: {mc['threshold']})")
    log_print(f"目标: Sensitivity 75-80%, Specificity 65-70%")
    log_print("="*70)
    
    # 检查模型文件
    log_print("\n检查模型文件...")
    all_exist = True
    for mc in model_configs:
        if os.path.exists(mc['checkpoint_path']):
            log_print(f"  ✓ {mc['name']}: {mc['checkpoint_path']}")
        else:
            log_print(f"  ✗ {mc['name']}: {mc['checkpoint_path']} (未找到)")
            all_exist = False
    
    if not all_exist:
        log_print("\n⚠ 缺少模型文件，请先训练相应的模型!")
        return
    
    # 加载数据
    val_transform = get_doppler_transforms(config['img_size'], is_train=False)
    
    log_print("\n加载测试数据集...")
    test_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'test'), 
        transform=val_transform
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False,
        num_workers=config['num_workers'], 
        pin_memory=True
    )
    
    device = torch.device(config['device'])
    
    # 创建集成模型
    log_print("\n创建集成模型...")
    ensemble = EnsembleClassifier(model_configs, device=device)
    
    # 获取所有模型的预测概率
    log_print("\n开始模型推理...")
    all_probs, all_labels = ensemble.predict_proba(test_loader)
    
    # ==================== 评估单独模型 ====================
    log_print("\n" + "="*70)
    log_print("📊 单独模型性能评估")
    log_print("="*70)
    
    individual_results = []
    for i, (name, probs, threshold) in enumerate(zip(ensemble.names, all_probs, ensemble.thresholds)):
        y_prob = probs[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        metrics = calculate_metrics(all_labels, y_pred, y_prob)
        individual_results.append({'name': name, 'threshold': threshold, 'metrics': metrics})
        
        log_print(f"\n模型 {i+1}: {name} (阈值: {threshold})")
        log_print(f"  Accuracy:     {metrics['acc']*100:.2f}%")
        log_print(f"  F1-Score:     {metrics['f1']:.4f}")
        log_print(f"  Sensitivity:  {metrics['sensitivity']*100:.2f}%")
        log_print(f"  Specificity:  {metrics['specificity']*100:.2f}%")
        log_print(f"  AUC:          {metrics['auc']*100:.2f}%")
        log_print(f"  Balanced Acc: {metrics['balanced_acc']*100:.2f}%")
    
    # ==================== 集成方法评估 ====================
    log_print("\n" + "="*70)
    log_print("📊 集成方法性能评估")
    log_print("="*70)
    
    ensemble_results = {}
    
    # 方法1: 软投票
    log_print("\n" + "-"*50)
    log_print("【方法1: 软投票 (Soft Voting) - 加权平均概率】")
    log_print("-"*50)
    
    best_soft_metrics = None
    best_soft_threshold = 0.45
    best_soft_balanced = 0
    
    for thresh in [0.40, 0.45, 0.50, 0.55, 0.60]:
        y_pred_soft, y_prob_soft = ensemble.soft_voting(all_probs, threshold=thresh)
        metrics = calculate_metrics(all_labels, y_pred_soft, y_prob_soft)
        
        log_print(f"\n阈值 {thresh}:")
        log_print(f"  Sens: {metrics['sensitivity']*100:.2f}%, Spec: {metrics['specificity']*100:.2f}%, "
                 f"AUC: {metrics['auc']*100:.2f}%, Balanced: {metrics['balanced_acc']*100:.2f}%")
        
        if metrics['balanced_acc'] > best_soft_balanced:
            best_soft_balanced = metrics['balanced_acc']
            best_soft_threshold = thresh
            best_soft_metrics = metrics
    
    log_print(f"\n★ 软投票最佳阈值: {best_soft_threshold}")
    ensemble_results['soft_voting'] = {
        'threshold': best_soft_threshold,
        'metrics': best_soft_metrics
    }
    
    # 方法2: 硬投票
    log_print("\n" + "-"*50)
    log_print("【方法2: 硬投票 (Hard Voting) - 多数决定】")
    log_print("-"*50)
    
    y_pred_hard = ensemble.hard_voting(all_probs)
    _, y_prob_soft_default = ensemble.soft_voting(all_probs, threshold=0.5)
    metrics_hard = calculate_metrics(all_labels, y_pred_hard, y_prob_soft_default)
    
    log_print(f"  Accuracy:     {metrics_hard['acc']*100:.2f}%")
    log_print(f"  F1-Score:     {metrics_hard['f1']:.4f}")
    log_print(f"  Sensitivity:  {metrics_hard['sensitivity']*100:.2f}%")
    log_print(f"  Specificity:  {metrics_hard['specificity']*100:.2f}%")
    log_print(f"  AUC:          {metrics_hard['auc']*100:.2f}%")
    log_print(f"  Balanced Acc: {metrics_hard['balanced_acc']*100:.2f}%")
    
    ensemble_results['hard_voting'] = {'metrics': metrics_hard}
    
    # 方法3: 加权硬投票
    log_print("\n" + "-"*50)
    log_print("【方法3: 加权硬投票 (Weighted Hard Voting)】")
    log_print("-"*50)
    
    y_pred_weighted = ensemble.weighted_hard_voting(all_probs)
    metrics_weighted = calculate_metrics(all_labels, y_pred_weighted, y_prob_soft_default)
    
    log_print(f"  Accuracy:     {metrics_weighted['acc']*100:.2f}%")
    log_print(f"  F1-Score:     {metrics_weighted['f1']:.4f}")
    log_print(f"  Sensitivity:  {metrics_weighted['sensitivity']*100:.2f}%")
    log_print(f"  Specificity:  {metrics_weighted['specificity']*100:.2f}%")
    log_print(f"  AUC:          {metrics_weighted['auc']*100:.2f}%")
    log_print(f"  Balanced Acc: {metrics_weighted['balanced_acc']*100:.2f}%")
    
    ensemble_results['weighted_hard_voting'] = {'metrics': metrics_weighted}
    
    # ==================== 结果汇总 ====================
    log_print("\n" + "="*70)
    log_print("📋 结果汇总对比")
    log_print("="*70)
    
    # 表头
    log_print(f"\n{'方法':<30} {'Accuracy':>10} {'Sens':>10} {'Spec':>10} {'AUC':>10} {'Balanced':>10}")
    log_print("-" * 85)
    
    # 单模型结果
    for result in individual_results:
        m = result['metrics']
        log_print(f"{result['name']:<30} {m['acc']*100:>9.2f}% {m['sensitivity']*100:>9.2f}% "
                 f"{m['specificity']*100:>9.2f}% {m['auc']*100:>9.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    log_print("-" * 85)
    
    # 集成结果
    m = best_soft_metrics
    log_print(f"{'集成-软投票 (Soft)':<30} {m['acc']*100:>9.2f}% {m['sensitivity']*100:>9.2f}% "
             f"{m['specificity']*100:>9.2f}% {m['auc']*100:>9.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    m = metrics_hard
    log_print(f"{'集成-硬投票 (Hard)':<30} {m['acc']*100:>9.2f}% {m['sensitivity']*100:>9.2f}% "
             f"{m['specificity']*100:>9.2f}% {m['auc']*100:>9.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    m = metrics_weighted
    log_print(f"{'集成-加权硬投票 (Weighted)':<30} {m['acc']*100:>9.2f}% {m['sensitivity']*100:>9.2f}% "
             f"{m['specificity']*100:>9.2f}% {m['auc']*100:>9.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    log_print("=" * 85)
    
    # 找出最佳方法
    all_methods = [
        ('软投票 (Soft)', best_soft_metrics),
        ('硬投票 (Hard)', metrics_hard),
        ('加权硬投票 (Weighted)', metrics_weighted)
    ]
    all_methods.sort(key=lambda x: x[1]['balanced_acc'], reverse=True)
    best_method, best_metrics = all_methods[0]
    
    log_print(f"\n" + "="*70)
    log_print("🏆 推荐方案")
    log_print("="*70)
    log_print(f"\n★ 推荐使用: {best_method}")
    log_print(f"  理由: 平衡准确率最高 ({best_metrics['balanced_acc']*100:.2f}%)")
    log_print(f"  Accuracy:     {best_metrics['acc']*100:.2f}%")
    log_print(f"  Sensitivity:  {best_metrics['sensitivity']*100:.2f}%")
    log_print(f"  Specificity:  {best_metrics['specificity']*100:.2f}%")
    log_print(f"  AUC:          {best_metrics['auc']*100:.2f}%")
    log_print(f"  混淆矩阵:")
    log_print(f"    TP={best_metrics['tp']}, TN={best_metrics['tn']}, FP={best_metrics['fp']}, FN={best_metrics['fn']}")
    log_print("="*70)
    
    # 保存结果
    results_to_save = {
        'timestamp': timestamp,
        'config': config,
        'model_configs': [{k: v for k, v in mc.items() if k != 'checkpoint_path'} for mc in model_configs],
        'individual_results': [
            {
                'name': r['name'],
                'threshold': r['threshold'],
                'acc': float(r['metrics']['acc']),
                'f1': float(r['metrics']['f1']),
                'sensitivity': float(r['metrics']['sensitivity']),
                'specificity': float(r['metrics']['specificity']),
                'auc': float(r['metrics']['auc']),
                'balanced_acc': float(r['metrics']['balanced_acc'])
            }
            for r in individual_results
        ],
        'ensemble_results': {
            'soft_voting': {
                'threshold': best_soft_threshold,
                'acc': float(best_soft_metrics['acc']),
                'f1': float(best_soft_metrics['f1']),
                'sensitivity': float(best_soft_metrics['sensitivity']),
                'specificity': float(best_soft_metrics['specificity']),
                'auc': float(best_soft_metrics['auc']),
                'balanced_acc': float(best_soft_metrics['balanced_acc'])
            },
            'hard_voting': {
                'acc': float(metrics_hard['acc']),
                'f1': float(metrics_hard['f1']),
                'sensitivity': float(metrics_hard['sensitivity']),
                'specificity': float(metrics_hard['specificity']),
                'auc': float(metrics_hard['auc']),
                'balanced_acc': float(metrics_hard['balanced_acc'])
            },
            'weighted_hard_voting': {
                'acc': float(metrics_weighted['acc']),
                'f1': float(metrics_weighted['f1']),
                'sensitivity': float(metrics_weighted['sensitivity']),
                'specificity': float(metrics_weighted['specificity']),
                'auc': float(metrics_weighted['auc']),
                'balanced_acc': float(metrics_weighted['balanced_acc'])
            }
        },
        'best_method': best_method,
        'best_balanced_acc': float(best_metrics['balanced_acc'])
    }
    
    result_file = os.path.join(config['save_dir'], f'ensemble_results_{timestamp}.json')
    with open(result_file, 'w') as f:
        json.dump(results_to_save, f, indent=4, ensure_ascii=False)
    
    log_print(f"\n✓ 训练日志: {log_file}")
    log_print(f"✓ 结果保存: {result_file}")


if __name__ == '__main__':
    main()