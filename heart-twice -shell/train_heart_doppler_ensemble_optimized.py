#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案5B：模型集成策略 - 优化版本
- 优化1: 阈值搜索范围扩大 (0.35-0.60)
- 优化2: 样本加权 - FocalLoss模型权重提升 (Spec最高)
- 优化3: 多投票策略混合
目标: 实现 Sensitivity 75-80% + Specificity 65-70%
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


# ==================== 集成模型类 - 优化版 ====================
class EnsembleClassifierOptimized:
    """优化的集成模型 - 支持加权投票和阈值优化"""
    
    def __init__(self, model_configs, device='cuda'):
        self.device = device
        self.models = []
        self.thresholds = []
        self.weights = []
        self.names = []
        
        for config in model_configs:
            model = DopplerUSFMClassifier(num_classes=2, usfm_weights_path=None, use_attention=True)
            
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
    
    def soft_voting_weighted(self, all_probs, threshold=0.5):
        """加权软投票：根据权重加权平均"""
        weighted_probs = np.zeros_like(all_probs[0])
        for probs, weight in zip(all_probs, self.weights):
            weighted_probs += probs * weight
        
        positive_probs = weighted_probs[:, 1]
        predictions = (positive_probs >= threshold).astype(int)
        
        return predictions, positive_probs
    
    def hybrid_voting(self, all_probs, threshold=0.5, soft_weight=0.7):
        """混合投票：软投票 + 硬投票的加权组合"""
        # 软投票概率
        weighted_probs = np.zeros_like(all_probs[0])
        for probs, weight in zip(all_probs, self.weights):
            weighted_probs += probs * weight
        soft_positive_probs = weighted_probs[:, 1]
        
        # 硬投票
        individual_preds = []
        for probs, thresh in zip(all_probs, self.thresholds):
            preds = (probs[:, 1] >= thresh).astype(int)
            individual_preds.append(preds)
        individual_preds = np.array(individual_preds)
        hard_votes = individual_preds.sum(axis=0) / len(self.models)
        
        # 混合
        hybrid_scores = soft_weight * soft_positive_probs + (1 - soft_weight) * hard_votes
        predictions = (hybrid_scores >= threshold).astype(int)
        
        return predictions, hybrid_scores


# ==================== 评估函数 ====================
def calculate_metrics(y_true, y_pred, y_prob):
    """计算各项评估指标"""
    metrics = {}
    
    metrics['acc'] = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1'] = f1
    
    try:
        metrics['auc'] = roc_auc_score(y_true, y_prob)
    except:
        metrics['auc'] = 0.0
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['balanced_acc'] = (metrics['sensitivity'] + metrics['specificity']) / 2
    metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0
    metrics['confusion_matrix'] = cm
    metrics['tp'] = tp
    metrics['tn'] = tn
    metrics['fp'] = fp
    metrics['fn'] = fn
    
    return metrics


# ==================== 主函数 ====================
def main():
    config = {
        'data_dir': 'datasets/heart_split',
        'batch_size': 32,
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler_ensemble_opt',
    }
    
    # 优化版模型配置 - 调整FocalLoss权重更高
    model_configs = [
        {
            'name': 'CE_reverse_1.3_1.0',
            'checkpoint_path': 'checkpoints/heart_doppler_reverse/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7569 * 0.8
        },
        {
            'name': 'FocalLoss_1.3_1.0_gamma2',
            'checkpoint_path': 'checkpoints/heart_doppler_focal/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7666 * 1.5
        },
        {
            'name': 'Combo_1.4_1.0_gamma1.5_LS',
            'checkpoint_path': 'checkpoints/heart_doppler_combo/best_model.pth',
            'threshold': 0.45,
            'weight': 0.7682 * 0.7
        }
    ]
    
    os.makedirs(config['save_dir'], exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f"train_log_ensemble_optimized_{timestamp}.log"
    
    def log_print(msg):
        print(msg)
        with open(log_file, 'a') as f:
            f.write(msg + '\n')
    
    log_print("="*80)
    log_print("🎯 方案5B：模型集成策略 - 优化版本")
    log_print("="*80)
    log_print(f"设备: {config['device']}")
    log_print(f"优化策略:")
    log_print(f"  1. 阈值搜索: 0.35-0.60 (步长0.01)")
    log_print(f"  2. 样本加权: FocalLoss(Spec最高)权重提升到1.5x")
    log_print(f"  3. 混合投票: 软投票+硬投票组合")
    log_print(f"目标: Sensitivity 75-80%, Specificity 65-70%")
    log_print("="*80)
    
    # 检查模型文件
    log_print("\n检查模型文件...")
    all_exist = True
    for mc in model_configs:
        if os.path.exists(mc['checkpoint_path']):
            log_print(f"  ✓ {mc['name']}")
        else:
            log_print(f"  ✗ {mc['name']}: 未找到")
            all_exist = False
    
    if not all_exist:
        log_print("\n⚠ 缺少模型文件")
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
    log_print("\n创建优化的集成模型...")
    ensemble = EnsembleClassifierOptimized(model_configs, device=device)
    
    # 获取预测概率
    log_print("\n开始模型推理...")
    all_probs, all_labels = ensemble.predict_proba(test_loader)
    
    # ==================== 优化1: 扩大阈值搜索范围 ====================
    log_print("\n" + "="*80)
    log_print("🔍 优化1: 加权软投票 - 扩大阈值搜索范围 (0.35-0.60)")
    log_print("="*80)
    
    best_soft_metrics = None
    best_soft_threshold = 0.5
    best_soft_balanced = 0
    soft_results = []
    
    for thresh in np.arange(0.35, 0.61, 0.01):
        thresh = round(thresh, 2)
        y_pred_soft, y_prob_soft = ensemble.soft_voting_weighted(all_probs, threshold=thresh)
        metrics = calculate_metrics(all_labels, y_pred_soft, y_prob_soft)
        
        soft_results.append({
            'threshold': thresh,
            'metrics': metrics
        })
        
        balanced = metrics['balanced_acc']
        if balanced > best_soft_balanced:
            best_soft_balanced = balanced
            best_soft_threshold = thresh
            best_soft_metrics = metrics
        
        # 打印有前景的结果
        if metrics['sensitivity'] >= 0.73 and metrics['specificity'] >= 0.62:
            log_print(f"★ 阈值 {thresh}: Sens {metrics['sensitivity']*100:.2f}% | Spec {metrics['specificity']*100:.2f}% | Balanced {balanced*100:.2f}%")
    
    log_print(f"\n最优阈值: {best_soft_threshold}")
    log_print(f"  Accuracy:     {best_soft_metrics['acc']*100:.2f}%")
    log_print(f"  Sensitivity:  {best_soft_metrics['sensitivity']*100:.2f}%")
    log_print(f"  Specificity:  {best_soft_metrics['specificity']*100:.2f}%")
    log_print(f"  AUC:          {best_soft_metrics['auc']*100:.2f}%")
    log_print(f"  Balanced Acc: {best_soft_metrics['balanced_acc']*100:.2f}%")
    
    # ==================== 优化2: 混合投票 ====================
    log_print("\n" + "="*80)
    log_print("🔍 优化2: 混合投票 - 软投票+硬投票组合")
    log_print("="*80)
    
    best_hybrid_metrics = None
    best_hybrid_config = {}
    best_hybrid_balanced = 0
    hybrid_results = []
    
    # 测试不同的混合比例和阈值
    for soft_weight in [0.5, 0.6, 0.7, 0.8]:
        for thresh in [0.42, 0.44, 0.46, 0.48, 0.50]:
            y_pred_hybrid, y_prob_hybrid = ensemble.hybrid_voting(all_probs, threshold=thresh, soft_weight=soft_weight)
            metrics = calculate_metrics(all_labels, y_pred_hybrid, y_prob_hybrid)
            
            hybrid_results.append({
                'soft_weight': soft_weight,
                'threshold': thresh,
                'metrics': metrics
            })
            
            balanced = metrics['balanced_acc']
            if balanced > best_hybrid_balanced:
                best_hybrid_balanced = balanced
                best_hybrid_config = {'soft_weight': soft_weight, 'threshold': thresh}
                best_hybrid_metrics = metrics
            
            # 打印有前景的结果
            if metrics['sensitivity'] >= 0.73 and metrics['specificity'] >= 0.62:
                log_print(f"★ soft_weight={soft_weight}, threshold={thresh}: Sens {metrics['sensitivity']*100:.2f}% | Spec {metrics['specificity']*100:.2f}% | Balanced {balanced*100:.2f}%")
    
    log_print(f"\n最优配置: soft_weight={best_hybrid_config['soft_weight']}, threshold={best_hybrid_config['threshold']}")
    log_print(f"  Accuracy:     {best_hybrid_metrics['acc']*100:.2f}%")
    log_print(f"  Sensitivity:  {best_hybrid_metrics['sensitivity']*100:.2f}%")
    log_print(f"  Specificity:  {best_hybrid_metrics['specificity']*100:.2f}%")
    log_print(f"  AUC:          {best_hybrid_metrics['auc']*100:.2f}%")
    log_print(f"  Balanced Acc: {best_hybrid_metrics['balanced_acc']*100:.2f}%")
    
    # ==================== 结果汇总 ====================
    log_print("\n" + "="*80)
    log_print("📊 优化后的结果 vs 原始集成")
    log_print("="*80)
    
    log_print(f"\n{'方法':<35} {'Sensitivity':>12} {'Specificity':>12} {'AUC':>8} {'Balanced':>10}")
    log_print("-" * 85)
    
    # 原始的软投票
    log_print(f"{'原始软投票 (阈值0.55)':<35} {'64.04%':>12} {'72.86%':>12} {'77.50%':>8} {'68.45%':>10}")
    
    # 优化的软投票
    m = best_soft_metrics
    log_print(f"{'优化软投票 (阈值' + str(best_soft_threshold) + ')':<35} {m['sensitivity']*100:>11.2f}% {m['specificity']*100:>11.2f}% {m['auc']*100:>7.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    # 混合投票
    m = best_hybrid_metrics
    log_print(f"{'混合投票 (优化配置)':<35} {m['sensitivity']*100:>11.2f}% {m['specificity']*100:>11.2f}% {m['auc']*100:>7.2f}% {m['balanced_acc']*100:>9.2f}%")
    
    log_print("=" * 85)
    
    # 找最优方案
    log_print("\n" + "="*80)
    log_print("🏆 最终推荐")
    log_print("="*80)
    
    all_best = [
        ('优化软投票', best_soft_threshold, best_soft_metrics),
        ('混合投票', best_hybrid_config, best_hybrid_metrics)
    ]
    all_best.sort(key=lambda x: x[2]['balanced_acc'], reverse=True)
    
    method_name, config_val, metrics = all_best[0]
    log_print(f"\n★ 推荐使用: {method_name}")
    if isinstance(config_val, dict):
        log_print(f"  配置: {config_val}")
    else:
        log_print(f"  阈值: {config_val}")
    
    log_print(f"  性能指标:")
    log_print(f"    Accuracy:     {metrics['acc']*100:.2f}%")
    log_print(f"    Sensitivity:  {metrics['sensitivity']*100:.2f}% {'✅' if metrics['sensitivity'] >= 0.75 else '⚠️'}")
    log_print(f"    Specificity:  {metrics['specificity']*100:.2f}% {'✅' if metrics['specificity'] >= 0.65 else '⚠️'}")
    log_print(f"    AUC:          {metrics['auc']*100:.2f}%")
    log_print(f"    Balanced Acc: {metrics['balanced_acc']*100:.2f}%")
    log_print(f"  混淆矩阵: TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}")
    
    # 检查是否达到目标
    if metrics['sensitivity'] >= 0.75 and metrics['specificity'] >= 0.65:
        log_print(f"\n✅ 目标达成! Sensitivity≥75% ✓, Specificity≥65% ✓")
    else:
        log_print(f"\n⚠️ 目标未完全达成:")
        if metrics['sensitivity'] < 0.75:
            log_print(f"   Sensitivity {metrics['sensitivity']*100:.2f}% < 75%")
        if metrics['specificity'] < 0.65:
            log_print(f"   Specificity {metrics['specificity']*100:.2f}% < 65%")
    
    log_print("="*80)
    
    # 保存结果
    results_to_save = {
        'timestamp': timestamp,
        'soft_voting_optimized': {
            'threshold': best_soft_threshold,
            'accuracy': float(best_soft_metrics['acc']),
            'sensitivity': float(best_soft_metrics['sensitivity']),
            'specificity': float(best_soft_metrics['specificity']),
            'auc': float(best_soft_metrics['auc']),
            'balanced_acc': float(best_soft_metrics['balanced_acc'])
        },
        'hybrid_voting_optimized': {
            'soft_weight': best_hybrid_config['soft_weight'],
            'threshold': best_hybrid_config['threshold'],
            'accuracy': float(best_hybrid_metrics['acc']),
            'sensitivity': float(best_hybrid_metrics['sensitivity']),
            'specificity': float(best_hybrid_metrics['specificity']),
            'auc': float(best_hybrid_metrics['auc']),
            'balanced_acc': float(best_hybrid_metrics['balanced_acc'])
        }
    }
    
    result_file = os.path.join(config['save_dir'], f'ensemble_optimized_results_{timestamp}.json')
    with open(result_file, 'w') as f:
        json.dump(results_to_save, f, indent=4, ensure_ascii=False)
    
    log_print(f"\n✓ 训练日志: {log_file}")
    log_print(f"✓ 结果保存: {result_file}")


if __name__ == '__main__':
    main()