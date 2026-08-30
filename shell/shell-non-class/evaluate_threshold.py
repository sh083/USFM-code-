#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案3：调整决策阈值评估脚本
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入原有模块
from train_heart_doppler import DopplerHeartDataset, DopplerUSFMClassifier, get_doppler_transforms


def get_predictions_and_probs(model, dataloader, device):
    """获取所有预测概率和真实标签"""
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='获取预测概率'):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_probs), np.array(all_labels)


def evaluate_with_threshold(probs, labels, threshold):
    """使用指定阈值评估"""
    preds = (probs >= threshold).astype(int)
    
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', zero_division=0
    )
    
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    try:
        auc = roc_auc_score(labels, probs)
    except:
        auc = 0.0
    
    return {
        'threshold': threshold,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'confusion_matrix': cm,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }


def find_optimal_threshold(probs, labels, method='youden'):
    """找到最优阈值"""
    thresholds = np.arange(0.1, 0.9, 0.01)
    results = []
    
    for thresh in thresholds:
        metrics = evaluate_with_threshold(probs, labels, thresh)
        
        if method == 'youden':
            score = metrics['sensitivity'] + metrics['specificity'] - 1
        elif method == 'f1':
            score = metrics['f1']
        elif method == 'balanced':
            score = np.sqrt(metrics['sensitivity'] * metrics['specificity'])
        else:
            score = metrics['f1']
        
        metrics['score'] = score
        results.append(metrics)
    
    best_idx = np.argmax([r['score'] for r in results])
    return results[best_idx], results


def plot_threshold_analysis(results, save_path):
    """绘制阈值分析图"""
    thresholds = [r['threshold'] for r in results]
    sensitivities = [r['sensitivity'] for r in results]
    specificities = [r['specificity'] for r in results]
    f1_scores = [r['f1'] for r in results]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(thresholds, sensitivities, 'b-', label='Sensitivity', linewidth=2)
    ax.plot(thresholds, specificities, 'r-', label='Specificity', linewidth=2)
    ax.plot(thresholds, f1_scores, 'g-', label='F1-Score', linewidth=2)
    ax.axvline(x=0.5, color='gray', linestyle=':', label='Default (0.5)')
    
    ax.set_xlabel('Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Metrics vs Threshold', fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✓ 图已保存: {save_path}")


def main():
    print("="*70)
    print("方案3：决策阈值优化评估")
    print("="*70)
    
    config = {
        'data_dir': 'datasets/heart_split',
        'model_path': 'checkpoints/heart_doppler/best_model.pth',
        'batch_size': 16,
        'img_size': 224,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints/heart_doppler'
    }
    
    device = torch.device(config['device'])
    print(f"设备: {device}")
    
    # 加载模型
    print("\n加载最佳模型...")
    checkpoint = torch.load(config['model_path'], map_location=device)
    
    model = DopplerUSFMClassifier(
        num_classes=2,
        usfm_weights_path=None,
        use_attention=True
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载完成")
    
    # 加载测试集
    print("\n加载测试集...")
    val_transform = get_doppler_transforms(config['img_size'], is_train=False)
    test_dataset = DopplerHeartDataset(
        os.path.join(config['data_dir'], 'test'),
        transform=val_transform,
        color_space='RGB'
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size'],
        shuffle=False, 
        num_workers=config['num_workers']
    )
    
    # 获取预测概率
    print("\n获取预测概率...")
    probs, labels = get_predictions_and_probs(model, test_loader, device)
    
    # 评估不同阈值
    print("\n" + "="*70)
    print("不同阈值的评估结果")
    print("="*70)
    
    test_thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    
    print(f"\n{'阈值':<8} {'Acc':<8} {'F1':<8} {'Sens':<10} {'Spec':<10} {'漏诊':<6} {'误报':<6}")
    print("-" * 66)
    
    for thresh in test_thresholds:
        m = evaluate_with_threshold(probs, labels, thresh)
        print(f"{thresh:<8.2f} {m['accuracy']:<8.4f} {m['f1']:<8.4f} "
              f"{m['sensitivity']:<10.4f} {m['specificity']:<10.4f} "
              f"{m['fn']:<6d} {m['fp']:<6d}")
    
    # 找最优阈值
    print("\n" + "="*70)
    print("最优阈值分析")
    print("="*70)
    
    methods = ['youden', 'f1', 'balanced']
    names = {
        'youden': '约登指数法',
        'f1': 'F1最大化',
        'balanced': '几何平均法'
    }
    
    for method in methods:
        opt, all_res = find_optimal_threshold(probs, labels, method)
        print(f"\n【{names[method]}】 最优阈值: {opt['threshold']:.2f}")
        print(f"  Acc: {opt['accuracy']:.4f}, F1: {opt['f1']:.4f}")
        print(f"  Sens: {opt['sensitivity']:.4f}, Spec: {opt['specificity']:.4f}")
        print(f"  混淆矩阵: TN={opt['tn']}, FP={opt['fp']}, FN={opt['fn']}, TP={opt['tp']}")
    
    # 绘图
    _, all_results = find_optimal_threshold(probs, labels, 'f1')
    plot_threshold_analysis(all_results, os.path.join(config['save_dir'], 'threshold_analysis.png'))
    
    # 推荐
    print("\n" + "="*70)
    print("📌 推荐阈值")
    print("="*70)
    
    # 找 Sensitivity >= 0.75 且 Specificity 最高的阈值
    best = None
    for thresh in np.arange(0.3, 0.7, 0.01):
        m = evaluate_with_threshold(probs, labels, thresh)
        if m['sensitivity'] >= 0.75:
            if best is None or m['specificity'] > best['specificity']:
                best = m
    
    if best:
        print(f"\n推荐阈值: {best['threshold']:.2f}")
        print(f"  Sensitivity: {best['sensitivity']:.4f} (≥75%)")
        print(f"  Specificity: {best['specificity']:.4f}")
        print(f"  F1: {best['f1']:.4f}")
        print(f"  漏诊: {best['fn']} 例, 误报: {best['fp']} 例")
    
    # 与默认对比
    d = evaluate_with_threshold(probs, labels, 0.5)
    print(f"\n与默认阈值(0.5)对比:")
    print(f"  默认 -> Sens: {d['sensitivity']:.4f}, Spec: {d['specificity']:.4f}, 漏诊: {d['fn']}, 误报: {d['fp']}")
    if best:
        print(f"  推荐 -> Sens: {best['sensitivity']:.4f}, Spec: {best['specificity']:.4f}, 漏诊: {best['fn']}, 误报: {best['fp']}")
    
    print("\n✓ 分析完成!")


if __name__ == '__main__':
    main()
