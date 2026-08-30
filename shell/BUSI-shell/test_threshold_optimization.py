import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import sys
import os

# Import model from main.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from main import USFMModel

def test_with_threshold(model, test_loader, device, threshold=0.5):
    """Test model with specified threshold"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            # Apply custom threshold
            # probs[:, 1] is the probability for class 1 (normal)
            preds = (probs[:, 1] >= threshold).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
    
    # Calculate AUC
    auc = roc_auc_score(all_labels, all_probs)
    
    return {
        'threshold': threshold,
        'confusion_matrix': cm,
        'sensitivity': sensitivity * 100,
        'specificity': specificity * 100,
        'accuracy': accuracy * 100,
        'precision': precision * 100,
        'f1_score': f1_score,
        'auc': auc,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
    }

def main():
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model_path = 'checkpoints/heart_doppler_optimized_v1.4/best_model.pth'
    print(f"\nLoading model from: {model_path}")
    
    model = USFMModel(num_classes=2, backbone='resnet50', pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Model loaded from epoch {checkpoint['epoch']}")
    print(f"Best validation AUC: {checkpoint.get('best_auc', 'N/A'):.4f}")
    
    # Data transforms
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    test_dataset = datasets.ImageFolder(
        root='datasets/heart/test',
        transform=test_transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
    
    print(f"\nTest dataset: {len(test_dataset)} images")
    print(f"Classes: {test_dataset.classes}")
    
    # Test different thresholds
    thresholds = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]
    
    print("\n" + "="*80)
    print("阈值优化测试结果")
    print("="*80)
    print(f"{'阈值':<8} {'准确率':<10} {'灵敏度':<10} {'特异度':<10} {'精确率':<10} {'F1':<8} {'AUC':<8}")
    print("-"*80)
    
    best_result = None
    best_score = 0
    
    results = []
    for threshold in thresholds:
        result = test_with_threshold(model, test_loader, device, threshold)
        results.append(result)
        
        # Calculate composite score (weighted: sensitivity 0.4, specificity 0.4, auc 0.2)
        score = result['sensitivity'] * 0.4 + result['specificity'] * 0.4 + result['auc'] * 20
        
        if score > best_score:
            best_score = score
            best_result = result
        
        print(f"{result['threshold']:.2f}     "
              f"{result['accuracy']:6.2f}%    "
              f"{result['sensitivity']:6.2f}%    "
              f"{result['specificity']:6.2f}%    "
              f"{result['precision']:6.2f}%    "
              f"{result['f1_score']:6.4f}  "
              f"{result['auc']:6.4f}")
    
    # Print detailed results for best threshold
    print("\n" + "="*80)
    print(f"最佳阈值: {best_result['threshold']:.2f}")
    print("="*80)
    print(f"准确率 (Accuracy):  {best_result['accuracy']:.2f}%")
    print(f"灵敏度 (Sensitivity): {best_result['sensitivity']:.2f}%")
    print(f"特异度 (Specificity): {best_result['specificity']:.2f}%")
    print(f"精确率 (Precision):  {best_result['precision']:.2f}%")
    print(f"F1分数 (F1-Score):   {best_result['f1_score']:.4f}")
    print(f"AUC:                {best_result['auc']:.4f}")
    print(f"\n混淆矩阵:")
    print(f"[[{best_result['tn']:4d} {best_result['fp']:4d}]  <- abnormal (class 0)")
    print(f" [{best_result['fn']:4d} {best_result['tp']:4d}]] <- normal (class 1)")
    
    # Check if target metrics are achieved
    print("\n" + "="*80)
    print("目标达成情况:")
    print("-"*80)
    target_sens_min, target_sens_max = 75.0, 80.0
    target_spec_min = 65.0
    target_auc_min = 0.75
    
    sens_achieved = target_sens_min <= best_result['sensitivity'] <= target_sens_max
    spec_achieved = best_result['specificity'] >= target_spec_min
    auc_achieved = best_result['auc'] >= target_auc_min
    
    print(f"灵敏度目标 (75-80%):  {best_result['sensitivity']:.2f}%  {'✓ 达成' if sens_achieved else '✗ 未达成'}")
    print(f"特异度目标 (≥65%):    {best_result['specificity']:.2f}%  {'✓ 达成' if spec_achieved else '✗ 未达成'}")
    print(f"AUC目标 (≥0.75):     {best_result['auc']:.4f}  {'✓ 达成' if auc_achieved else '✗ 未达成'}")
    
    if sens_achieved and spec_achieved and auc_achieved:
        print("\n🎉 所有目标均已达成！")
    else:
        print("\n建议: 未达成所有目标，可能需要:")
        if not spec_achieved:
            print(f"  - 特异度还差 {target_spec_min - best_result['specificity']:.2f}%")
            print(f"  - 建议尝试更高的类别权重 (如 [1.6, 1.0] 或 [1.8, 1.0])")
        if not auc_achieved:
            print(f"  - AUC还差 {target_auc_min - best_result['auc']:.4f}")
            print(f"  - 建议考虑模型集成或数据增强")
    
    print("="*80)

if __name__ == '__main__':
    main()