#!/usr/bin/env python
# 对比V10所有版本的训练结果
import re
import os
from glob import glob

print("=" * 90)
print(" " * 30 + "🔍 V10系列训练结果对比")
print("=" * 90)

# 查找所有V10训练日志
log_files = {
    'V10.1.9': 'training_V10_1_9_PROGRESSIVE_20251105_224411.log',
    'V10.2.1': 'training_V10_2_1_MALIGNANT_FOCUS_20251106_182853.log',
    'V10.2.2': 'training_V10_2_1_MALIGNANT_FOCUS_20251106_190012.log',
}

# 添加最新的V10.2.3日志
v10_2_3_logs = sorted(glob('training_V10_2_3_FOCAL_GAMMA4_5_*.log'))
if v10_2_3_logs:
    log_files['V10.2.3'] = v10_2_3_logs[-1]

results = {}

for version, log_file in log_files.items():
    if not os.path.exists(log_file):
        print(f"⚠️  {version}: 日志文件不存在 ({log_file})")
        continue
    
    with open(log_file, 'r') as f:
        content = f.read()
    
    # 提取最佳准确率
    best_acc_match = re.search(r'Best validation accuracy: (0\.\d+)', content)
    best_acc = float(best_acc_match.group(1)) * 100 if best_acc_match else 0
    
    # 提取所有混淆矩阵
    cms = re.findall(
        r'Confusion matrix:\s*\[\[(\d+)\s+(\d+)\s+(\d+)\]\s*\[(\d+)\s+(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\s+(\d+)\]\]',
        content
    )
    
    if not cms:
        print(f"⚠️  {version}: 未找到混淆矩阵")
        continue
    
    # 找到最佳Malignant召回率
    best_malig_recall = 0
    best_malig_cm = None
    
    for cm_data in cms:
        cm = [[int(x) for x in cm_data[0:3]],
              [int(x) for x in cm_data[3:6]],
              [int(x) for x in cm_data[6:9]]]
        malig_recall = cm[1][1] / 66 * 100
        if malig_recall > best_malig_recall:
            best_malig_recall = malig_recall
            best_malig_cm = cm
    
    results[version] = {
        'best_acc': best_acc,
        'confusion': best_malig_cm,
        'malig_recall': best_malig_recall,
        'log_file': log_file
    }

# 显示对比表格
print(f"\n{'版本':<12} {'整体准确率':>12} {'Benign召回':>12} {'Malignant召回':>14} {'Normal召回':>12} {'Malig误判':>10}")
print("-" * 90)

for version in ['V10.1.9', 'V10.2.1', 'V10.2.2', 'V10.2.3']:
    if version not in results:
        continue
    
    r = results[version]
    cm = r['confusion']
    
    benign_r = cm[0][0] / 87 * 100
    malig_r = cm[1][1] / 66 * 100
    normal_r = cm[2][2] / 83 * 100
    malig_fn = cm[1][0]  # 误判为Benign的数量
    
    print(f"{version:<12} {r['best_acc']:>11.2f}% {benign_r:>11.2f}% {malig_r:>13.2f}% {normal_r:>11.2f}% {malig_fn:>10}")

print("\n" + "=" * 90)
print("📈 关键指标趋势")
print("=" * 90)

if 'V10.2.3' in results:
    v2_2 = results.get('V10.2.2', {})
    v2_3 = results['V10.2.3']
    
    if v2_2:
        cm_2_2 = v2_2['confusion']
        cm_2_3 = v2_3['confusion']
        
        malig_2_2 = cm_2_2[1][1] / 66 * 100
        malig_2_3 = cm_2_3[1][1] / 66 * 100
        
        benign_2_2 = cm_2_2[0][0] / 87 * 100
        benign_2_3 = cm_2_3[0][0] / 87 * 100
        
        print(f"\n🎯 V10.2.3 vs V10.2.2 对比：")
        print(f"  • Malignant召回率: {malig_2_2:.2f}% → {malig_2_3:.2f}% ({malig_2_3-malig_2_2:+.2f}%)")
        print(f"  • Benign召回率: {benign_2_2:.2f}% → {benign_2_3:.2f}% ({benign_2_3-benign_2_2:+.2f}%)")
        print(f"  • Malignant误判: {cm_2_2[1][0]} → {cm_2_3[1][0]} ({cm_2_3[1][0]-cm_2_2[1][0]:+d})")
        
        if malig_2_3 >= malig_2_2 and benign_2_3 > benign_2_2:
            print(f"\n✅ gamma=4.5效果更好！建议使用V10.2.3模型")
        elif malig_2_3 < malig_2_2:
            print(f"\n⚠️  Malignant召回率下降，建议保持gamma=5.0")
        else:
            print(f"\n💡 需要进一步评估测试集性能")

print("\n" + "=" * 90)

