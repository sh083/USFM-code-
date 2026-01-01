# 🧪 V10.2.1 Malignant Focus 测试指南

## 📋 测试目标

在V10.1.9 (88.98%准确率) 基础上，**降低Malignant假阴性率**：
- **主要目标**: Malignant召回率从 72.7% → **80%+**
- **次要目标**: 保持整体准确率在 **85%+**
- **可接受代价**: Normal和Benign召回率略微降低

---

## 🚀 快速开始

### **方法1: 使用专用脚本 (推荐)**

```bash
cd /home/guozhong/mydirectory/USFM-master
chmod +x RUN_V10_2_1_MALIGNANT_FOCUS.sh
bash RUN_V10_2_1_MALIGNANT_FOCUS.sh
```

### **方法2: 直接运行Python**

```bash
cd /home/guozhong/mydirectory/USFM-master
python main.py experiment=task/BUSI_finetune
```

**注意**: 配置文件已自动设置为 `alpha_strategy: v10_2_1_malignant_focus`

---

## ⚙️ 策略配置详解

### **三阶段Alpha权重调整**

#### **Stage 0 (Epoch 0-14): Normal强化阶段**
```python
Alpha: [0.70, 1.00, 1.35]
归一化后: [0.169, 0.242, 0.589]
```
**目的**:
- 确保Normal特征充分学习
- 防止Normal被忽视
- 为后续阶段打基础

#### **Stage 1 (Epoch 15-34): Malignant强化阶段** 🔥
```python
Alpha: [0.82, 1.15, 1.10]
归一化后: [0.198, 0.278, 0.524]
```
**目的**:
- **强化Malignant权重 (1.15x)**
- 提升对Malignant特征的敏感度
- 降低假阴性率

**关键改进**:
- 相比V10.1.9的1.05x，提升至1.15x
- 增加10%的Malignant关注度
- 重点区分Benign和Malignant

#### **Stage 2 (Epoch 35+): 持续强化阶段**
```python
Alpha: [0.90, 1.18, 1.00]
归一化后: [0.217, 0.286, 0.497]
```
**目的**:
- **持续强化Malignant (1.18x)**
- 稳定三类平衡
- 保持高性能

**关键改进**:
- 相比V10.1.9的1.05x，提升至1.18x
- Malignant权重保持在高位
- Normal回归正常水平

---

## 📊 预期结果分析

### **最佳情况**
```
              预测
实际      Benign  Malignant  Normal
Benign      75       10         2     ← 86.2% (可接受降低)
Malignant   10       53         3     ← 80.3% ✅ (目标达成)
Normal       0        1        82     ← 98.8% ✅ (仍然优秀)

整体准确率: 86-88%
```

### **可接受情况**
```
              预测
实际      Benign  Malignant  Normal
Benign      73       12         2     ← 83.9%
Malignant   12       53         1     ← 80.3% ✅ (目标达成)
Normal       0        2        81     ← 97.6% ✅

整体准确率: 85-86%
```

### **不理想情况** (需要调整)
```
如果出现以下情况，需要重新评估:
1. Malignant召回率仍 < 78%
2. Normal召回率 < 90%
3. 整体准确率 < 83%
```

---

## 📈 监控指标

### **训练过程中重点关注**

1. **实时查看准确率**
   ```bash
   tail -f training_V10_2_1_MALIGNANT_FOCUS_*.log | grep "Max accuracy"
   ```

2. **查看混淆矩阵**
   ```bash
   tail -f training_V10_2_1_MALIGNANT_FOCUS_*.log | grep -A 3 "Confusion matrix"
   ```

3. **监控Alpha权重切换**
   ```bash
   grep "switching alpha" training_V10_2_1_MALIGNANT_FOCUS_*.log
   ```

### **训练完成后分析**

```bash
# 查看最佳准确率
grep "Max accuracy" training_V10_2_1_MALIGNANT_FOCUS_*.log | tail -1

# 查看最终混淆矩阵 (最佳epoch)
grep "Confusion matrix" training_V10_2_1_MALIGNANT_FOCUS_*.log | grep -A 3 "🎯 Validation accuracy improved" | tail -4

# 查看Early Stopping信息
grep "Early stopping" training_V10_2_1_MALIGNANT_FOCUS_*.log
```

---

## 🎯 成功标准

### ✅ **完全成功**
- Malignant召回率 ≥ 80%
- Normal召回率 ≥ 95%
- Benign召回率 ≥ 85%
- 整体准确率 ≥ 86%

### ✅ **部分成功**
- Malignant召回率 ≥ 78%
- Normal召回率 ≥ 92%
- Benign召回率 ≥ 82%
- 整体准确率 ≥ 84%

### ❌ **需要重新调整**
- Malignant召回率 < 78%
- Normal召回率 < 90%
- 整体准确率 < 83%

---

## 🔧 结果不理想时的调整方案

### **情况1: Malignant提升不够**

**问题**: Malignant召回率 < 78%

**解决方案**: 进一步增强Malignant权重
```python
# 修改 usdsgen/trainer/cls_trainer.py
stage1 = scaled_alpha(0.78, 1.20, 1.10)  # Malignant 1.15→1.20
stage2 = scaled_alpha(0.88, 1.22, 1.00)  # Malignant 1.18→1.22
```

### **情况2: Normal/Benign下降太多**

**问题**: Normal < 90% 或 Benign < 80%

**解决方案**: 减小调整幅度
```python
# 修改 usdsgen/trainer/cls_trainer.py
stage1 = scaled_alpha(0.85, 1.12, 1.10)  # Benign 0.82→0.85, Malignant 1.15→1.12
stage2 = scaled_alpha(0.92, 1.15, 1.00)  # Benign 0.90→0.92, Malignant 1.18→1.15
```

### **情况3: 整体准确率下降明显**

**问题**: 整体准确率 < 83%

**解决方案**: 回退到V10.1.9
```yaml
# 修改 configs/experiment/task/BUSI_finetune.yaml
alpha_strategy: v10_1_9_progressive  # 回退到88.98%的模型
```

---

## 📊 与V10.1.9对比表

| 指标 | V10.1.9 | V10.2.1目标 | 变化 |
|------|---------|-------------|------|
| **整体准确率** | 88.98% | 85-88% | -1~4% |
| **Benign召回率** | 90.8% | 85-88% | -3~6% |
| **Malignant召回率** | 72.7% | **80%+** | **+7%+** 🎯 |
| **Normal召回率** | 100% | 95-98% | -2~5% |
| **Malignant假阴性** | 18个 | **≤13个** | **-5个+** 🎯 |

---

## 🧪 实验记录模板

训练完成后，请记录以下信息：

```
# V10.2.1 实验记录

## 基本信息
- 训练时间: [填写]
- 最佳Epoch: [填写]
- 训练耗时: [填写]

## 性能指标
- 整体准确率: [填写] %
- Benign召回率: [填写] %
- Malignant召回率: [填写] %
- Normal召回率: [填写] %

## 混淆矩阵
```
[填写混淆矩阵]
```

## 与V10.1.9对比
- 整体准确率: 88.98% → [填写] % ([填写]%)
- Malignant召回率: 72.7% → [填写] % ([填写]%)
- Malignant假阴性: 18个 → [填写]个 ([填写]个)

## 结论
- [ ] 完全成功 - 所有目标达成
- [ ] 部分成功 - 主要目标达成
- [ ] 需要调整 - 未达预期

## 下一步计划
[填写]
```

---

## ⏱️ 预计训练时间

根据V10.1.9的经验：
- **每个Epoch**: ~6秒
- **预计总Epoch**: 100-150 (Early Stopping)
- **预计总时长**: **10-15分钟**

---

## 📞 常见问题

### Q1: 如何确认配置是否正确？
**A**: 训练开始后查看日志，应该看到：
```
Using V10.2.1 MALIGNANT-FOCUS alpha schedule
Stage boundaries: [0, 15, 35]
```

### Q2: 如何知道Alpha权重何时切换？
**A**: 查看日志中的：
```
🔄 Epoch 15: switching alpha weights: [0.198, 0.278, 0.524]
🔄 Epoch 35: switching alpha weights: [0.217, 0.286, 0.497]
```

### Q3: 训练中途可以停止吗？
**A**: 可以，按 `Ctrl+C` 停止。最佳模型会自动保存。

### Q4: 如果效果不好，如何恢复V10.1.9？
**A**: 修改配置文件：
```yaml
alpha_strategy: v10_1_9_progressive
```
然后重新训练即可。

### Q5: 可以调整Stage边界吗？
**A**: 可以，在配置文件中添加：
```yaml
alpha_stage1_start: 20  # 默认15
alpha_stage2_start: 40  # 默认35
```

---

## 🎓 医学意义

### **为什么要降低Malignant假阴性？**

1. **医学风险**
   - 假阴性 = 漏诊恶性肿瘤
   - 可能延误治疗时机
   - 后果严重

2. **现状分析**
   - V10.1.9: 18/66个Malignant被误判 (27.3%)
   - 意味着近1/3的恶性肿瘤可能被遗漏

3. **改进目标**
   - 降至≤13个 (假阴性率≤20%)
   - 提升到80%召回率
   - 更符合临床应用标准

### **可接受的代价**

- Benign召回率降低5-8%是可接受的
  - 假阳性 < 假阴性的危害
  - 过度诊断优于漏诊

- Normal召回率降低2-5%是可接受的
  - 健康人群误判为疾病
  - 可通过后续复查纠正

---

## 📝 测试检查清单

训练前检查：
- [ ] 配置文件已更新为 `v10_2_1_malignant_focus`
- [ ] 脚本有执行权限 (`chmod +x`)
- [ ] GPU可用且内存充足
- [ ] 磁盘空间充足 (日志文件)

训练中监控：
- [ ] Alpha权重在Epoch 15和35切换
- [ ] 训练loss稳定下降
- [ ] 准确率逐步提升
- [ ] 无异常错误信息

训练后分析：
- [ ] 记录最佳准确率和Epoch
- [ ] 保存混淆矩阵
- [ ] 对比V10.1.9的结果
- [ ] 决定是否采用新模型

---

**🚀 准备好了吗？开始测试吧！**

```bash
bash RUN_V10_2_1_MALIGNANT_FOCUS.sh
```

**祝测试顺利！期待看到更低的假阴性率！** 🎯

