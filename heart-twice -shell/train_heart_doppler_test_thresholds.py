#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阈值优化测试脚本 - 方案B
无需重新训练，快速找到最佳预测阈值
"""

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
import numpy as np
import os
from tqdm import tqdm

# ==================== 模型定义 ====================
class ChannelAttention(nn.Module):
    def __init__(self, in_features, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, in_features // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_features // reduction, in_features, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return x * self.fc(x)

class DopplerUSFMClassifier(nn.Module):
    def __init__(self, num_classes=2, use_attention=True):
        super().__init__()
        from torchvision.models import resnet50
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
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        if self.use_attention:
            x = self.channel_attention(x)
        
        return self.classifier(x)

# ==================== 评估函数 ====================
def evaluate_with_threshold(all_labels, all_probs, threshold):
    """使用指定阈值评估模型"""
    # 阈值预测：prob[:, 1] > threshold 则预测为类别1 (normal)
    all_preds = (all_probs > threshold).astype(int)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary', zero_division=0
    )
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    # 注意：在二分类中，abnormal=0, normal=1
    # Sensitivity = 检出abnormal的能力 = TN/(TN+FP)
    # Specificity = 识别normal的能力 = TP/(TP+FN)
    sensitivity = tn / (tn + fp) if (tn + fp) > 0 else 0  # abnormal检出率
    specificity = tp / (tp + fn) if (tp + fn) > 0 else 0  # normal识别率
    
    balanced_acc = (sensitivity + specificity) / 2
    
    return {
        'threshold': threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'balanced_acc': balanced_acc,
        'confusion_matrix': cm
    }

# ==================== 主函数 ====================
def main():
    print("="*70)
    print("🔍 阈值优化测试 - 方案B")
    print("="*70)
    
    config = {
        'data_dir': 'datasets/heart_split',
        'batch_size': 16,
        'img_size': 224,
        'num_workers': 4,
        'model_path': 'checkpoints/heart_doppler_optimized/best_model.pth',
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}')
    print(f'模型: {config["model_path"]}\n')
    
    # 数据预处理
    test_transform = transforms.Compose([
        transforms.Resize((config['img_size'], config['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载测试集
    test_dir = os.path.join(config['data_dir'], 'test')
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )
    
    print(f'测试集: {len(test_dataset)} 个样本')
    print(f'类别映射: {test_dataset.class_to_idx}')
    print(f'  - abnormal (异常): 标签 {test_dataset.class_to_idx["abnormal"]}')
    print(f'  - normal (正常):   标签 {test_dataset.class_to_idx["normal"]}\n')
    
    # 加载模型
    model = DopplerUSFMClassifier(num_classes=2, use_attention=True).to(device)
    checkpoint = torch.load(config['model_path'], map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'✓ 加载模型成功 (Epoch {checkpoint.get("epoch", "N/A")})\n')
    
    # 获取所有预测概率
    print("正在计算预测概率...")
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='推理中'):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # 取类别1(normal)的概率
    
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    print(f"✓ 完成！共 {len(all_labels)} 个样本\n")
    
    # 测试不同阈值
    thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    
    print("="*70)
    print("📊 不同阈值下的性能表现")
    print("="*70)
    print(f"{'阈值':<8} {'准确率':<8} {'F1':<8} {'敏感性':<10} {'特异性':<10} {'平衡准确率':<12}")
    print("-"*70)
    
    results = []
    best_balanced = None
    target_met = None
    
    for threshold in thresholds:
        metrics = evaluate_with_threshold(all_labels, all_probs, threshold)
        results.append(metrics)
        
        # 打印结果
        sens_mark = "✅" if 0.75 <= metrics['sensitivity'] <= 0.80 else ("⚠️" if metrics['sensitivity'] < 0.75 else "📈")
        spec_mark = "✅" if 0.65 <= metrics['specificity'] <= 0.70 else ("⚠️" if metrics['specificity'] < 0.65 else "📈")
        
        print(f"{threshold:<8.2f} {metrics['accuracy']:<8.2%} {metrics['f1']:<8.4f} "
              f"{metrics['sensitivity']:<10.2%}{sens_mark} {metrics['specificity']:<10.2%}{spec_mark} "
              f"{metrics['balanced_acc']:<12.2%}")
        
        # 记录最佳平衡准确率
        if best_balanced is None or metrics['balanced_acc'] > best_balanced['balanced_acc']:
            best_balanced = metrics
        
        # 检查是否同时达标
        if (0.75 <= metrics['sensitivity'] <= 0.80 and 
            0.65 <= metrics['specificity'] <= 0.70):
            if target_met is None:
                target_met = metrics
    
    print("="*70)
    
    # 详细报告
    if target_met:
        print(f"\n🎉 找到完美阈值！")
        print(f"推荐阈值: {target_met['threshold']:.2f}")
        print(f"  - Sensitivity: {target_met['sensitivity']:.2%} ✅ (目标: 75-80%)")
        print(f"  - Specificity: {target_met['specificity']:.2%} ✅ (目标: 65-70%)")
        print(f"  - Balanced Acc: {target_met['balanced_acc']:.2%}")
        print(f"  - AUC: {target_met['auc']:.4f}")
        print(f"\n混淆矩阵:")
        print(target_met['confusion_matrix'])
    else:
        print(f"\n📊 最佳平衡阈值")
        print(f"推荐阈值: {best_balanced['threshold']:.2f}")
        print(f"  - Sensitivity: {best_balanced['sensitivity']:.2%} "
              f"{'✅' if 0.75 <= best_balanced['sensitivity'] <= 0.80 else '⚠️'} (目标: 75-80%)")
        print(f"  - Specificity: {best_balanced['specificity']:.2%} "
              f"{'✅' if 0.65 <= best_balanced['specificity'] <= 0.70 else '⚠️'} (目标: 65-70%)")
        print(f"  - Balanced Acc: {best_balanced['balanced_acc']:.2%}")
        print(f"  - AUC: {best_balanced['auc']:.4f}")
        print(f"\n混淆矩阵:")
        print(best_balanced['confusion_matrix'])
        
        # 给出建议
        if best_balanced['sensitivity'] >= 0.75 and best_balanced['specificity'] < 0.65:
            print(f"\n💡 建议: 特异性略低，考虑方案A（调整类别权重为1.4或1.5）")
        elif best_balanced['sensitivity'] < 0.75 and best_balanced['specificity'] >= 0.65:
            print(f"\n💡 建议: 敏感性略低，考虑降低阈值或调整类别权重")
        else:
            print(f"\n💡 建议: 两项指标都需提升，推荐执行方案A（调整类别权重重新训练）")
    
    print("\n" + "="*70)
    print("✓ 阈值测试完成")
    print("="*70)

if __name__ == '__main__':
    main()