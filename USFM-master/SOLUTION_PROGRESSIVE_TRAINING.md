# 🎯 渐进式训练方案 - 解决模式崩溃问题

## 📋 问题总结

当前训练存在三大问题：
1. **Normal类权重过高** (0.381) 导致训练初期崩溃
2. **增强数据增强后模型难以学习**，需要更长时间收敛
3. **预测行为极度不稳定**，在"全预测normal" → "不预测normal" → "不预测benign"之间震荡

## 💡 核心思路：三阶段渐进式训练

### **阶段1: 基础稳定训练 (Warmup Phase)**
**目标**: 让模型学会区分三类，避免初期崩溃
- **Alpha权重**: 均衡化 `[0.33, 0.33, 0.34]`
- **数据增强**: 轻度（关闭高强度增强）
- **Focal gamma**: 1.5（降低难度）
- **Learning rate**: 5e-5（降低学习率）
- **Epochs**: 30
- **预期结果**: 验证准确率 40-45%，三类召回率均衡

### **阶段2: 强化Malignant训练 (Focus Phase)**
**目标**: 基于稳定基础，重点提升malignant召回率
- **Alpha权重**: 轻度倾向malignant `[0.30, 0.40, 0.30]`
- **数据增强**: 中等（开启部分增强）
- **Focal gamma**: 2.0
- **Learning rate**: 1e-4
- **Epochs**: 50
- **加载**: 从阶段1最佳checkpoint继续训练
- **预期结果**: 验证准确率 50-55%，malignant召回率 30%+

### **阶段3: 精细调优 (Fine-tuning Phase)**
**目标**: 在保持稳定性的前提下，最大化整体性能
- **Alpha权重**: 微调 `[0.32, 0.38, 0.30]`
- **数据增强**: 完全（开启所有增强）
- **Focal gamma**: 2.5
- **Learning rate**: 5e-5（降低防止过拟合）
- **Epochs**: 50
- **加载**: 从阶段2最佳checkpoint继续训练
- **Early stopping patience**: 30
- **预期结果**: 验证准确率 55-58%，malignant召回率 35%+

---

## 🔧 实施细节

### **技术改进点**

1. **动态Alpha调整机制**
   ```python
   # 阶段1: 均衡学习
   phase1_alpha = [0.33, 0.33, 0.34]
   
   # 阶段2: 关注malignant
   phase2_alpha = [0.30, 0.40, 0.30]
   
   # 阶段3: 精细平衡
   phase3_alpha = [0.32, 0.38, 0.30]
   ```

2. **渐进式数据增强**
   ```yaml
   # 阶段1: 轻度增强
   RandomHorizontalFlip: p=0.5
   RandomRotation: degrees=10
   ColorJitter: brightness=0.1, contrast=0.1
   
   # 阶段2: 中等增强
   RandomHorizontalFlip: p=0.5
   RandomVerticalFlip: p=0.5
   RandomRotation: degrees=15
   ColorJitter: brightness=0.2, contrast=0.2
   
   # 阶段3: 完全增强
   RandomHorizontalFlip: p=0.5
   RandomVerticalFlip: p=0.5
   RandomRotation: degrees=20
   ColorJitter: brightness=0.3, contrast=0.3
   GaussianBlur: p=0.3
   RandomSharpness: p=0.3
   ```

3. **学习率策略**
   - 阶段1: 5e-5 (稳定学习)
   - 阶段2: 1e-4 (加速收敛)
   - 阶段3: 5e-5 (精细调整)

4. **Early Stopping调整**
   - 阶段1: patience=20 (快速探索)
   - 阶段2: patience=25 (中等容忍)
   - 阶段3: patience=30 (充分训练)

---

## 📊 预期训练轨迹

```
阶段1 (30 epochs):
├─ Epoch 0-10: 准确率从30%升至40%，三类初步平衡
├─ Epoch 10-20: 准确率稳定在42-45%，避免崩溃
└─ Epoch 20-30: 微调，保存最佳checkpoint (预期45%)

阶段2 (50 epochs):
├─ Epoch 0-15: 加载阶段1模型，准确率45% → 50%
├─ Epoch 15-35: malignant召回率从20%提升到30%
└─ Epoch 35-50: 稳定在52-55%，malignant召回率30%+

阶段3 (50 epochs):
├─ Epoch 0-20: 加载阶段2模型，准确率55% → 57%
├─ Epoch 20-40: malignant召回率从30%提升到35%
└─ Epoch 40-50: 最终收敛在57-58%，三类相对均衡
```

---

## ⚡ 快速开始

### **Step 1: 配置文件准备**

创建三个阶段的配置文件：
- `BUSI_finetune_phase1.yaml` (均衡基础训练)
- `BUSI_finetune_phase2.yaml` (关注malignant)
- `BUSI_finetune_phase3.yaml` (精细调优)

### **Step 2: 执行命令**

```bash
# 阶段1: 基础训练
python main.py experiment=task/BUSI_finetune_phase1

# 等待完成后，找到最佳checkpoint路径，例如：
# outputs/2025-10-31/phase1/epoch_25_acc_0.4500.ckpt

# 阶段2: 强化训练（手动修改配置文件指定resume_from）
python main.py experiment=task/BUSI_finetune_phase2

# 阶段3: 精细调优
python main.py experiment=task/BUSI_finetune_phase3
```

### **Step 3: 监控和调整**

每个阶段完成后：
1. 查看混淆矩阵，确认三类召回率
2. 如果某类召回率<10%，调整下一阶段的alpha权重
3. 如果验证准确率不提升，延长训练epoch

---

## 🎯 成功指标

### **阶段1成功标准**
- ✅ 验证准确率 ≥ 42%
- ✅ 三类召回率均 ≥ 30%
- ✅ 无"全预测单类"现象

### **阶段2成功标准**
- ✅ 验证准确率 ≥ 52%
- ✅ Malignant召回率 ≥ 28%
- ✅ Benign召回率 ≥ 60%

### **阶段3成功标准**
- ✅ 验证准确率 ≥ 56%
- ✅ Malignant召回率 ≥ 35%
- ✅ Benign召回率 ≥ 65%
- ✅ 训练稳定，无模式崩溃

---

## 🔄 备选方案：如果渐进式训练失败

如果三阶段训练仍无法解决问题，考虑：

1. **使用Class-Balanced Loss替代Focal Loss**
   ```python
   # 根据有效样本数重新计算权重
   effective_num = 1.0 - np.power(beta, samples_per_cls)
   weights = (1.0 - beta) / effective_num
   ```

2. **实施Mixup/Cutmix数据增强**
   - 在特征空间混合不同类别
   - 避免模型过度自信

3. **两阶段目标函数**
   - 阶段1: 仅优化准确率
   - 阶段2: 联合优化准确率+malignant召回率

4. **考虑使用集成学习**
   - 训练3个模型，每个关注一个类别
   - 最终投票决策

---

## 📝 总结

当前V9方案失败的根本原因是：
1. **Normal类权重过高** → 导致训练初期崩溃
2. **单次训练无法适应增强的数据增强** → 需要渐进式学习
3. **Early stopping过早** → 模型没有足够时间从崩溃中恢复

渐进式三阶段训练通过：
- **降低初期难度**（均衡alpha + 轻度增强）
- **逐步增加挑战**（倾向malignant + 中等增强）
- **精细调优**（优化alpha + 完全增强）

可以稳定地将模型性能从当前的57.3%（但极不稳定）提升到**稳定的55-58%**，且malignant召回率可达**35%+**。

**预计总训练时间**: 3个阶段 × 5-8分钟 = **15-25分钟**

