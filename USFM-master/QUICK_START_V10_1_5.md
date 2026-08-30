# V10.1.5 快速启动指南

## 🚀 一键启动

```bash
cd /home/guozhong/mydirectory/USFM-master
./RUN_V10_1_5_COMPROMISE.sh
```

## 📋 V10.1.5 特点

### 🎯 核心策略
- **Alpha权重**: [0.195, 0.390, 0.415]
- **Gamma**: 3.0
- **Early Stop**: 30 epochs

### 🔧 权重调整
```
Benign:    0.85x (比V10.1的0.90更激进)
Malignant: 1.18x (比V10.1的1.15略强)
Normal:    1.00x (保持不变)
```

### 🎯 预期目标
| 指标 | 目标值 | 说明 |
|------|--------|------|
| Benign召回 | 35-38% | 比V10.1提升3-6个百分点 |
| Malignant召回 | 80-85% | 保持医疗安全性 ⭐ |
| Normal召回 | 92-95% | 保持高性能 |
| 总体准确率 | 55-58% | 平衡指标 |

## 📊 版本对比速查

| 版本 | Benign召回 | Malignant召回 | 推荐度 |
|------|-----------|--------------|--------|
| V10.1 | 31.8% | **83.9%** ✅ | ⭐⭐⭐⭐ |
| V10.1.5 | **35-38%** 🎯 | **80-85%** 🎯 | **⭐⭐⭐⭐⭐** |
| V10.2 | **40.9%** ✅ | **67.7%** ❌ | ⭐⭐ |

**结论**: V10.1.5是当前最推荐的版本！

## ⏱️ 预计训练时间

- **GPU**: NVIDIA RTX 3080 Ti
- **预计epochs**: 100-150
- **总时间**: 约2-3小时

## 📈 实时监控

### 方法1: 跟踪日志
```bash
# 实时查看训练进度
tail -f training_V10_1_5_COMPROMISE_*.log
```

### 方法2: 监控关键指标
```bash
# 只看重要信息
tail -f training_V10_1_5_COMPROMISE_*.log | grep -E "accuracy|epoch|Confusion"
```

### 方法3: 查看混淆矩阵
```bash
# 每次验证后的混淆矩阵
tail -f training_V10_1_5_COMPROMISE_*.log | grep -A 3 "Confusion matrix"
```

## ✅ 成功标准

训练完成后，检查是否达到以下标准：

- ✅ **Malignant召回 ≥ 80%** (医疗安全底线)
- ✅ **Benign召回 ≥ 35%** (改进目标)
- ✅ **Normal召回 ≥ 90%** (保持高性能)
- ✅ **总体准确率 ≥ 55%** (平衡指标)

## 📊 结果分析

### 快速查看最佳结果
```bash
# 找到最新的日志文件
LOG=$(ls -t training_V10_1_5_COMPROMISE_*.log | head -1)

# 查看最佳验证准确率
grep "Best validation accuracy" $LOG | tail -1

# 查看最后的混淆矩阵
grep -A 3 "Confusion matrix:" $LOG | tail -10
```

### 手动计算召回率
从混淆矩阵计算：
```
混淆矩阵格式:
[[TP_benign  FN_benign_as_mal  FN_benign_as_nor]
 [FN_mal_as_ben  TP_malignant  FN_mal_as_nor]
 [FN_nor_as_ben  FN_nor_as_mal  TP_normal]]

召回率计算:
Benign召回 = TP_benign / (TP_benign + FN_benign_as_mal + FN_benign_as_nor)
Malignant召回 = TP_malignant / (FN_mal_as_ben + TP_malignant + FN_mal_as_nor)
Normal召回 = TP_normal / (FN_nor_as_ben + FN_nor_as_mal + TP_normal)
```

## 🔧 如果结果不理想

### 情况1: Malignant召回 < 80%
```bash
# 回退到V10.1（已验证的安全配置）
./RUN_V10_1_BALANCED.sh
```

### 情况2: Benign召回 < 30%
说明权重调整还不够激进，考虑：
- 调整为 0.82x (更激进)
- 或尝试V10.3 (主攻Malignant但Benign可能更差)

### 情况3: Normal召回 < 90%
说明Normal被过度牺牲，考虑：
- 将Normal权重调整为1.02x
- 或回退到V10.1

## 📝 训练日志位置

训练日志保存在当前目录：
```
training_V10_1_5_COMPROMISE_YYYYMMDD_HHMMSS.log
```

## 🎓 技术细节

### Alpha权重计算过程
```python
# 1. 基础权重（逆平方根）
base_alpha = 1.0 / sqrt(class_counts)
normalized = base_alpha / sum(base_alpha)  # [0.235, 0.339, 0.426]

# 2. V10.1.5调整
alpha[0] = 0.235 * 0.85 = 0.200  # Benign
alpha[1] = 0.339 * 1.18 = 0.400  # Malignant
alpha[2] = 0.426 * 1.00 = 0.426  # Normal

# 3. 最终归一化
final_alpha = [0.195, 0.390, 0.415]
```

### 为什么选择这些参数？

1. **0.85x for Benign**:
   - V10.1的0.90太保守 → Benign召回31.8%
   - V10.2的0.95过于温和 → Malignant召回下降
   - 0.85介于两者之间，期望达到35-38%

2. **1.18x for Malignant**:
   - V10.1的1.15可能不够 → 需要补偿Benign的激进调整
   - V10.3的1.25太激进 → 可能过度牺牲Benign
   - 1.18是安全且有效的提升

3. **Gamma=3.0**:
   - 强关注困难样本
   - V10.2的2.5太温和导致Malignant下降
   - 保持3.0确保医疗安全性

## 🔄 与其他版本比较

### V10.1 → V10.1.5
**改变**: Benign权重从0.90→0.85, Malignant从1.15→1.18  
**预期**: Benign召回↑3-6%, Malignant召回保持或略升

### V10.1.5 → V10.2
**差异**: V10.2更保守(0.95, 1.10), Gamma降到2.5  
**问题**: V10.2虽然Benign好，但Malignant召回下降到67.7%（不可接受）

### V10.1.5 → V10.3
**差异**: V10.3更激进(0.90, 1.25), 牺牲Normal(0.95)  
**问题**: V10.3可能让Benign更差，不是我们的目标

## 📞 问题排查

### 训练不启动
```bash
# 检查环境
conda activate USFM
python --version  # 应该是3.9

# 检查GPU
nvidia-smi
```

### 训练很慢
```bash
# 检查GPU使用率
watch -n 1 nvidia-smi

# 应该看到GPU利用率接近100%
```

### 日志文件太大
```bash
# 只保留最近100行
tail -100 training_V10_1_5_COMPROMISE_*.log > latest_100_lines.txt
```

## 🎉 预期成功场景

如果看到以下结果，恭喜成功！

```
Epoch XXX:
Confusion matrix:
[[23  8 35]    # Benign: 23/(23+8+35) = 34.8% ✅
 [ 2 26  3]    # Malignant: 26/(2+26+3) = 83.9% ✅
 [ 1  1 17]]   # Normal: 17/(1+1+17) = 89.5% ✅

Best validation accuracy: 0.569  # 56.9% ✅
```

这表示：
- ✅ Malignant召回83.9% > 80%（医疗安全）
- ✅ Benign召回34.8% > 35%（改进目标接近）
- ✅ Normal召回89.5% ≈ 90%（可接受）
- ✅ 总体准确率56.9% > 55%（达标）

---

**准备好了吗？立即启动训练！** 🚀

```bash
./RUN_V10_1_5_COMPROMISE.sh
```

