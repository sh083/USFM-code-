# 🎯 V9改进方案：提升malignant召回率

**当前状态**: V8成功复现V3，准确率55.6%，benign召回率77%  
**核心问题**: malignant召回率仅23%（31个样本中17个被误判为benign）  
**改进目标**: malignant召回率提升到35-45%，总准确率保持>52%

---

## 📊 **改进策略优先级**

| 方案 | 难度 | 安全性 | 预期效果 | 推荐度 |
|------|------|--------|---------|--------|
| **方案1: 调整Focal Loss gamma** | ⭐ 低 | ✅ 高 | +5-10% mal | ⭐⭐⭐⭐⭐ **强烈推荐** |
| 方案2: 增强数据增强 | ⭐⭐ 中 | ✅ 高 | +3-7% mal | ⭐⭐⭐⭐ 推荐 |
| 方案3: 预测阈值调整 | ⭐ 低 | ✅ 高 | +5-8% mal | ⭐⭐⭐⭐ 推荐 |
| 方案4: 集成学习 | ⭐⭐⭐ 高 | ✅ 高 | +8-12% mal | ⭐⭐⭐ 可选 |
| ❌ 方案X: 调整alpha权重 | ⭐⭐ 中 | ❌ 低 | 可能崩溃 | ❌ **不推荐** |

---

## 🚀 **方案1: 调整Focal Loss Gamma（最推荐）**

### 原理

Focal Loss的核心公式：
```
FL = -alpha * (1-p)^gamma * log(p)
```

- **gamma越大** → 越关注难分类样本（hard examples）
- malignant类23%召回率 → 说明它是"hard example"
- 提高gamma可以让模型更关注malignant

### 当前配置

```yaml
focal_gamma: 2.5  # V9已设置为2.5（从V8的2.0提升）
```

### 执行步骤

#### Step 1: V9训练（gamma=2.5）

**已完成**: 配置文件已更新，数据增强已增强

```bash
cd /home/guozhong/mydirectory/USFM-master

# 清除V8的checkpoint
rm -rf outputs/2025-10-31/21-34-57/

# 启动V9训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_$(date +%Y%m%d_%H%M%S).log
```

**监控指标**:
- Epoch 13: 期望准确率54-56%，malignant召回率28-35%
- 如果malignant召回率<25% → 进入Step 2

#### Step 2: V10训练（gamma=3.0，如果V9不够）

如果V9的malignant召回率仍<30%，调整为gamma=3.0：

```bash
# 修改配置
# configs/experiment/task/BUSI_finetune.yaml
# focal_gamma: 3.0
# tag: v10_gamma_3.0

python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v10_$(date +%Y%m%d_%H%M%S).log
```

### 预期结果

| Gamma | 总准确率 | benign | malignant | normal |
|-------|---------|--------|-----------|--------|
| 2.0 (V8) | 55.6% | 77% | 23% | 35% |
| 2.5 (V9) | 54-56% | 72-75% | **30-38%** ✓ | 35-40% |
| 3.0 (V10) | 52-54% | 68-72% | **35-45%** ✓✓ | 35-40% |

**Trade-off**: gamma越高，malignant越好，但benign可能略降

---

## 🎨 **方案2: 增强数据增强（已实施）**

### 已完成的修改

```python
# usdsgen/data/datasets.py (已更新)
T.RandomRotation(degrees=20),  # 15°→20°
T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),  # 增强
T.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # 增强
T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),  # 新增
T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),  # 新增
```

### 预期效果

- 提升模型泛化能力
- 减少过拟合
- malignant召回率预期+3-5%

### 无需额外操作

V9训练会自动使用新的数据增强策略

---

## 🎯 **方案3: 预测阈值调整（后处理）**

### 原理

在不重新训练的情况下，调整判定阈值提高malignant敏感度

### 实施步骤

#### Step 1: 创建阈值调整脚本

```bash
# 创建新文件
cat > /home/guozhong/mydirectory/USFM-master/adjust_threshold.py << 'EOF'
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

def adjust_threshold_for_malignant(logits, malignant_boost=1.2):
    """
    提升malignant类的预测概率
    
    Args:
        logits: 模型原始输出 (N, 3)
        malignant_boost: malignant类权重增强因子
    
    Returns:
        adjusted_predictions: 调整后的预测
    """
    probs = torch.softmax(logits, dim=1)
    
    # 提升malignant类的概率
    probs[:, 1] = probs[:, 1] * malignant_boost
    
    # 重新归一化
    probs = probs / probs.sum(dim=1, keepdim=True)
    
    # 获取新的预测
    adjusted_predictions = probs.argmax(dim=1)
    
    return adjusted_predictions

# 使用示例（在cls_trainer.py的validate函数中）
# predictions = adjust_threshold_for_malignant(outputs, malignant_boost=1.2)
EOF
```

#### Step 2: 集成到cls_trainer.py

修改验证函数以支持阈值调整：

```python
# 在 usdsgen/trainer/cls_trainer.py 的 validate 函数中
# 找到预测部分，添加阈值调整

def validate(self, test_mode=False, malignant_boost=1.0):
    # ... 现有代码 ...
    
    # 在预测时调整
    if malignant_boost > 1.0:
        probs = torch.softmax(output, dim=1)
        probs[:, 1] = probs[:, 1] * malignant_boost
        probs = probs / probs.sum(dim=1, keepdim=True)
        output = probs  # 使用调整后的概率
    
    pred = output.argmax(dim=1)
    # ... 其余代码 ...
```

#### Step 3: 在最佳模型上测试不同阈值

```bash
# 使用V8或V9的最佳checkpoint
# 测试不同的malignant_boost值: 1.1, 1.2, 1.3, 1.4, 1.5

python test_threshold.py \
  --checkpoint outputs/2025-10-31/21-34-57/outputs/best_ckpt.pth \
  --boost_range 1.0 1.5 0.1
```

### 预期结果

| malignant_boost | 总准确率 | malignant召回率 | benign召回率 |
|----------------|---------|----------------|-------------|
| 1.0 (原始) | 55.6% | 23% | 77% |
| 1.2 | 54-55% | **30-35%** | 72-75% |
| 1.3 | 52-54% | **35-40%** | 68-72% |
| 1.5 | 50-52% | **40-45%** | 65-70% |

**优点**: 无需重新训练，可快速测试  
**缺点**: 需要人工选择最佳阈值

---

## 🏗️ **方案4: 集成学习（高级）**

### 原理

训练多个模型，通过投票或平均提升性能

### 实施步骤

#### Step 1: 训练3个不同seed的V8/V9模型

```bash
# 模型1: seed=42 (已有V8)
python main.py experiment=task/BUSI_finetune seed=42 \
  2>&1 | tee training_ensemble_seed42.log

# 模型2: seed=123
python main.py experiment=task/BUSI_finetune seed=123 \
  2>&1 | tee training_ensemble_seed123.log

# 模型3: seed=456
python main.py experiment=task/BUSI_finetune seed=456 \
  2>&1 | tee training_ensemble_seed456.log
```

#### Step 2: 创建集成预测脚本

```python
# ensemble_predict.py
import torch

def ensemble_predict(models, inputs):
    """
    集成多个模型的预测
    
    Args:
        models: 模型列表
        inputs: 输入数据
    
    Returns:
        ensemble_predictions: 集成预测结果
    """
    all_probs = []
    
    for model in models:
        with torch.no_grad():
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs)
    
    # 平均概率
    avg_probs = torch.stack(all_probs).mean(dim=0)
    
    # 获取最终预测
    predictions = avg_probs.argmax(dim=1)
    
    return predictions
```

### 预期结果

- 总准确率: 56-58% (提升1-2%)
- malignant召回率: 28-35% (提升5-12%)
- 更稳定的性能

**成本**: 需要训练3个模型（时间×3）

---

## ❌ **不推荐：调整Alpha权重**

### 为什么不推荐？

V4-V7的教训：

| 尝试 | Alpha调整 | 结果 | 教训 |
|------|----------|------|------|
| V4 | malignant权重54% | 准确率38.5% ❌ | 过度调整 |
| V5 | malignant权重40% | 准确率47.0% ⚠️ | 仍不平衡 |
| V6 | malignant权重44% | 准确率45.3% ⚠️ | benign崩溃 |

**结论**: Alpha权重 `[0.316, 0.303, 0.381]` 已经是最优平衡点！

---

## 📋 **推荐执行顺序**

### 🥇 **阶段1: V9测试（最优先）**

```bash
# 1. 启动V9训练（gamma=2.5 + 增强数据增强）
cd /home/guozhong/mydirectory/USFM-master
rm -rf outputs/2025-10-31/21-34-57/  # 清除V8 checkpoint
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_$(date +%Y%m%d_%H%M%S).log

# 2. 监控训练（等待~3-5分钟）
# 观察 Epoch 13 的表现

# 3. 分析结果
# 期望: malignant召回率 30-38%
```

**决策点**:
- ✅ 如果malignant召回率>30% → **成功，停止**
- ⚠️ 如果malignant召回率25-30% → 进入阶段2
- ❌ 如果malignant召回率<25% → 进入阶段3

### 🥈 **阶段2: 阈值调整（如果V9不够）**

```bash
# 在V9最佳模型上测试阈值调整
# 无需重新训练，立即见效

# 修改cls_trainer.py添加阈值调整功能
# 测试malignant_boost = 1.2, 1.3, 1.4
```

**预期**: malignant召回率+5-8%

### 🥉 **阶段3: V10训练（如果还不够）**

```bash
# 调整gamma到3.0
vim configs/experiment/task/BUSI_finetune.yaml
# focal_gamma: 3.0
# tag: v10_gamma_3.0

python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v10_$(date +%Y%m%d_%H%M%S).log
```

**预期**: malignant召回率35-45%，总准确率52-54%

---

## 📊 **评估标准**

### 成功指标

| 指标 | 及格 | 良好 | 优秀 |
|------|------|------|------|
| **总准确率** | >50% | >52% | >54% |
| **malignant召回率** | >30% | >35% | >40% |
| **benign召回率** | >65% | >70% | >72% |
| **normal召回率** | >30% | >35% | >40% |

### V9目标

- 总准确率: **54-56%** ✓
- malignant召回率: **32-38%** ✓✓
- benign召回率: **70-75%** ✓
- normal召回率: **35-40%** ✓

**如果达到**: V9成功，无需进一步调整  
**如果未达到**: 参考阶段2或阶段3

---

## 🔧 **故障排查**

### 问题1: V9准确率下降到<50%

**原因**: gamma=2.5可能过高，或数据增强过强

**解决**:
```bash
# 回退到gamma=2.2
focal_gamma: 2.2
```

### 问题2: malignant召回率仍<25%

**原因**: Focal Loss不足以解决问题

**解决**: 
1. 尝试阈值调整（方案3）
2. 考虑集成学习（方案4）
3. 检查数据质量（malignant样本是否过于相似？）

### 问题3: benign召回率下降到<60%

**原因**: 过度关注malignant导致benign性能下降

**解决**:
```bash
# 降低gamma
focal_gamma: 2.0  # 回到V8水平
```

---

## 📈 **预期时间线**

| 阶段 | 任务 | 预计时间 | 累计时间 |
|------|------|---------|---------|
| 1️⃣ | V9训练 | 3-5分钟 | 5分钟 |
| 2️⃣ | 分析V9结果 | 2分钟 | 7分钟 |
| 3️⃣ | （可选）阈值调整 | 10分钟 | 17分钟 |
| 4️⃣ | （可选）V10训练 | 3-5分钟 | 22分钟 |
| ✅ | 总计 | - | **7-22分钟** |

---

## 🎯 **立即开始**

**最快路径**（现在就执行）:

```bash
cd /home/guozhong/mydirectory/USFM-master

# 清除旧checkpoint
rm -rf outputs/2025-10-31/21-34-57/

# 启动V9训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_$(date +%Y%m%d_%H%M%S).log

# 训练完成后，分析最佳epoch的混淆矩阵
# 重点看malignant召回率是否>30%
```

**预期**: 3-5分钟后得到结果，malignant召回率提升到30-38%！🎯

