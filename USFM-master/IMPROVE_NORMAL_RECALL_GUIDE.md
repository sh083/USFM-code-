# 🎯 提升Normal召回率 - 完整解决方案

## 📊 问题分析

**当前状态** (最新V10.1训练 - 20251103):
- Normal召回率: **30.8%** (8/26) ❌
- 18个Normal被误判为Benign (69.2%)
- 问题根源: **WeightedRandomSampler的随机性 + 数据不平衡**

**目标状态** (首次V10.1训练 - 20251102):
- Normal召回率: **94.7%** ✅
- Malignant召回率: **83.9%** ✅
- Benign召回率: **31.8%** (需改进)

---

## 🔧 解决方案：三步走策略

### **方案A: 固定随机采样（推荐）** ⭐

**原理**: 固定WeightedRandomSampler的种子，确保每次训练使用相同的采样顺序

#### 步骤1: 修改数据加载器，固定采样种子

修改 `usdsgen/data/make_dataloader.py`:

```python
# 在WeightedRandomSampler中添加generator参数
import torch

# 创建固定种子的生成器
def get_train_loader(dataset, config):
    # ... 原有代码 ...
    
    if use_weighted_sampler:
        # 🎯 关键修改：添加固定种子的generator
        g = torch.Generator()
        g.manual_seed(42)  # 固定种子，确保可复现
        
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=g  # ← 添加这行
        )
        
        return DataLoader(
            dataset,
            batch_size=config.data.batch_size,
            sampler=sampler,
            num_workers=config.data.num_workers,
            pin_memory=True,
            drop_last=True,
        )
```

#### 步骤2: 重新运行V10.1训练

```bash
#!/bin/bash
# 运行固定种子的V10.1训练

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_FIXED_SEED_${TIMESTAMP}.log"

echo "🎯 使用固定采样种子运行 V10.1 训练"
echo "目标: 复现首次训练的高Normal召回率"

python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=v10_1_balanced \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    seed=42 \
    2>&1 | tee "${LOG_FILE}"
```

---

### **方案B: 调整Alpha权重，增强Normal（备选）**

如果方案A效果不理想，可以尝试提升Normal的权重。

#### 步骤1: 添加新的Alpha策略 V10.1.7

修改 `usdsgen/trainer/cls_trainer.py`，在 `v10_1_5_compromise` 之后添加:

```python
elif alpha_strategy == 'v10_1_7_boost_normal':
    # 🎯 V10.1.7: 提升Normal权重，解决召回率低问题
    # 目标: Normal召回 85-90%, Malignant召回 75-80%, Benign召回 35-40%
    alpha = 1.0 / torch.sqrt(class_counts)
    alpha = alpha / alpha.sum()  # [0.235, 0.339, 0.426]
    
    # 策略: 保持benign(0.90x)，适度提升malignant(1.15x)，大幅提升normal(1.30x)
    alpha[0] = alpha[0] * 0.90  # benign: 降低到 0.212
    alpha[1] = alpha[1] * 1.15  # malignant: 提升到 0.390
    alpha[2] = alpha[2] * 1.30  # normal: 大幅提升到 0.554
    alpha = alpha / alpha.sum()  # 归一化后: [0.184, 0.338, 0.478]
    self.logger.info(f"   Using V10.1.7 BOOST-NORMAL alpha strategy")
```

#### 步骤2: 创建训练脚本

```bash
#!/bin/bash
# RUN_V10_1_7_BOOST_NORMAL.sh

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_7_BOOST_NORMAL_${TIMESTAMP}.log"

echo "🎯 启动 V10.1.7 BOOST-NORMAL 训练"
echo "策略: 提升Normal权重 alpha=[0.184, 0.338, 0.478]"

python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=v10_1_7_boost_normal \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"
```

---

### **方案C: 检查数据质量（诊断性）**

Normal样本被大量误判为Benign可能说明数据本身存在问题。

#### 步骤1: 可视化被误判的Normal样本

创建 `analyze_misclassified_normal.py`:

```python
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np

# 1. 加载验证集
val_dataset = datasets.ImageFolder('datasets/BUSI_with_GT/val')

# 2. 加载训练好的模型
model = torch.load('outputs/best_model.pth')
model.eval()

# 3. 找出被误判的Normal样本
misclassified_normal = []
for idx, (img, label) in enumerate(val_dataset):
    if label == 2:  # Normal类
        with torch.no_grad():
            pred = model(img.unsqueeze(0))
            pred_class = pred.argmax(dim=1).item()
            if pred_class == 0:  # 被误判为Benign
                misclassified_normal.append((idx, img, pred))

# 4. 可视化前10个误判样本
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, (idx, img, pred) in enumerate(misclassified_normal[:10]):
    ax = axes[i // 5, i % 5]
    ax.imshow(img.permute(1, 2, 0))
    ax.set_title(f'Normal → Benign\nConf: {pred[0].max():.2f}')
    ax.axis('off')
plt.savefig('misclassified_normal_samples.png')
print(f"找到 {len(misclassified_normal)} 个被误判的Normal样本")
```

---

## 🎯 推荐执行顺序

### **第一优先级: 方案A（固定采样种子）**
- **优点**: 
  - 无需重新训练，只需修改代码
  - 能复现首次训练的好结果
  - 解决根本问题（随机性）
- **预期效果**: Normal召回率 85-95%
- **时间成本**: 2-3小时训练

### **第二优先级: 方案B（调整权重）**
- **优点**:
  - 如果方案A不work，这是Plan B
  - 针对性提升Normal权重
- **预期效果**: Normal召回率 75-85%
- **时间成本**: 2-3小时训练

### **第三优先级: 方案C（数据诊断）**
- **优点**:
  - 发现数据质量问题
  - 可能需要人工审核数据标注
- **时间成本**: 1-2小时分析

---

## 📋 实施检查清单

- [ ] **步骤1**: 备份当前代码
  ```bash
  git add .
  git commit -m "Backup before fixing Normal recall"
  ```

- [ ] **步骤2**: 修改 `make_dataloader.py` 添加固定种子生成器

- [ ] **步骤3**: 清空旧的checkpoint
  ```bash
  rm -rf outputs/2025-11-*/checkpoints/
  ```

- [ ] **步骤4**: 运行固定种子训练

- [ ] **步骤5**: 监控训练进度
  ```bash
  tail -f training_V10_1_FIXED_SEED_*.log | grep -E "accuracy|Confusion"
  ```

- [ ] **步骤6**: 分析结果
  - Normal召回率是否恢复到85%+
  - Malignant召回率是否保持在80%+
  - 总体准确率是否在55-60%

---

## 🔍 预期结果对比

| 指标 | 当前(异常) | 方案A预期 | 方案B预期 |
|------|-----------|----------|----------|
| **Normal召回** | 30.8% ❌ | **90-95%** ✅ | **80-85%** ✅ |
| **Malignant召回** | 71.2% | **80-85%** ✅ | **75-80%** ✅ |
| **Benign召回** | 69.3% | **30-35%** | **35-40%** |
| **总体准确率** | 64.4% | **55-60%** | **58-62%** |

---

## ⚠️ 重要提醒

1. **不要追求总体准确率！** 
   - 医疗诊断场景下，Malignant和Normal的高召回率比总体准确率更重要
   - 宁可牺牲Benign召回率，也要保证关键类别

2. **固定所有随机性来源**:
   - ✅ 全局seed (已设置: `seed: 42`)
   - ✅ WeightedRandomSampler的generator seed (需添加)
   - ✅ 数据增强的随机性 (由全局seed控制)

3. **验证可复现性**:
   - 同一配置运行2次，结果应该完全一致
   - 如果不一致，说明还有隐藏的随机性来源

---

## 💡 快速启动

```bash
# 1. 应用方案A的修改
vim usdsgen/data/make_dataloader.py
# (添加generator参数)

# 2. 运行训练
bash RUN_V10_1_FIXED_SEED.sh

# 3. 实时监控
tail -f training_V10_1_FIXED_SEED_*.log | grep -E "accuracy|Confusion"
```

---

**预计完成时间**: 3-4小时（包括代码修改、训练、分析）

**成功标准**: Normal召回率 ≥ 85% AND Malignant召回率 ≥ 80%

