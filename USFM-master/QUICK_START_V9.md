# 🚀 V9改进快速开始指南

**当前状态**: V8成功达到55.6%准确率，benign召回率77%  
**核心问题**: malignant召回率仅23%  
**V9目标**: malignant召回率提升到30-38%

---

## ⚡ **1分钟快速开始**

```bash
cd /home/guozhong/mydirectory/USFM-master

# 启动V9训练（一键执行）
./run_v9.sh
```

**等待时间**: 3-5分钟  
**预期结果**: malignant召回率从23%提升到30-38%

---

## 📊 **V9改进内容**

### ✅ 已完成的修改

1. **Focal Loss Gamma调整**
   ```yaml
   focal_gamma: 2.0 → 2.5  # 更关注malignant难例
   ```

2. **增强数据增强**
   ```python
   # 新增变换
   T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3)
   T.RandomAdjustSharpness(sharpness_factor=2, p=0.3)
   
   # 增强现有变换
   T.RandomRotation(degrees=20)  # 15°→20°
   T.ColorJitter(brightness=0.3, ...)  # 增强
   ```

3. **保持V8成功配置**
   ```python
   alpha = [0.316, 0.303, 0.381]  # 不改变！
   ```

---

## 📋 **完整执行流程**

### Step 1: 启动V9训练

```bash
cd /home/guozhong/mydirectory/USFM-master

# 方式1: 使用脚本（推荐）
./run_v9.sh

# 方式2: 手动执行
rm -rf outputs/2025-10-31/21-34-57/  # 清除V8 checkpoint
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_$(date +%Y%m%d_%H%M%S).log
```

### Step 2: 等待训练完成

- **预计时间**: 3-5分钟
- **监控**: 观察terminal输出
- **关键Epoch**: Epoch 13（预期最佳）

### Step 3: 分析结果

```bash
# 自动分析（推荐）
./analyze_results.sh training_v9_*.log

# 手动查看
grep "Epoch 13" training_v9_*.log -A 20
grep "Best validation accuracy" training_v9_*.log
```

---

## 🎯 **预期结果**

### 目标指标

| 指标 | V8 | V9目标 | 说明 |
|------|-------|--------|------|
| **总准确率** | 55.6% | 54-56% | 允许略降1-2% |
| **benign召回率** | 77% | 70-75% | 允许略降 |
| **malignant召回率** | 23% | **32-38%** | **核心提升** |
| **normal召回率** | 35% | 35-40% | 保持或略升 |

### 成功标准

- ✅ **优秀**: malignant召回率≥35%
- ✅ **良好**: malignant召回率≥30%
- ⚠️ **及格**: malignant召回率≥25%
- ❌ **失败**: malignant召回率<25%

---

## 🔄 **后续行动方案**

### 场景1: V9成功（malignant≥30%）

```bash
# ✅ 无需进一步操作
# V9已达到目标

# 可选: 使用最佳checkpoint进行测试
python test.py --checkpoint outputs/最新目录/outputs/best_ckpt.pth
```

### 场景2: V9部分成功（malignant 25-30%）

**尝试阈值调整**（无需重新训练）:

```bash
# 创建测试脚本
python << 'EOF'
import torch
from cls_trainer import ClsTrainer

# 加载V9最佳模型
trainer = ClsTrainer.load_from_checkpoint("outputs/.../best_ckpt.pth")

# 测试不同阈值
for boost in [1.1, 1.2, 1.3, 1.4]:
    print(f"\nmalignant_boost = {boost}")
    trainer.validate(malignant_boost=boost)
EOF
```

**预期**: malignant召回率+5-8%

### 场景3: V9失败（malignant<25%）

**启动V10（gamma=3.0）**:

```bash
# 修改配置
vim configs/experiment/task/BUSI_finetune.yaml

# 改动:
# focal_gamma: 3.0  # 从2.5提升到3.0
# tag: v10_gamma_3.0

# 重新训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v10_$(date +%Y%m%d_%H%M%S).log
```

---

## 📁 **相关文件**

| 文件 | 路径 | 说明 |
|------|------|------|
| 详细改进方案 | `IMPROVEMENT_PLAN_V9.md` | 完整的改进策略和理论 |
| 训练脚本 | `run_v9.sh` | 一键启动V9训练 |
| 分析脚本 | `analyze_results.sh` | 自动分析训练结果 |
| 配置文件 | `configs/experiment/task/BUSI_finetune.yaml` | V9配置 |
| 数据增强 | `usdsgen/data/datasets.py` | 增强的数据变换 |
| Alpha权重 | `usdsgen/trainer/cls_trainer.py` | V8成功权重（不变） |

---

## ❓ **常见问题**

### Q1: V9会破坏V8的成功吗？

**A**: 不会。V9保持了V8成功的alpha权重`[0.316, 0.303, 0.381]`，只调整了gamma和数据增强。

### Q2: 如果V9效果不好怎么办？

**A**: 
1. gamma过高 → 降回2.0或2.2
2. 尝试阈值调整（无需重新训练）
3. 启动V10（gamma=3.0）

### Q3: 训练需要多长时间？

**A**: 3-5分钟（与V8相同）

### Q4: 可以同时运行V9和V8吗？

**A**: 可以，但建议清除V8的checkpoint以避免混淆。

### Q5: 如何恢复V8？

**A**: 
```bash
# 修改配置
vim configs/experiment/task/BUSI_finetune.yaml
# focal_gamma: 2.0
# tag: v8_exact_v3_replica

# 重新训练
python main.py experiment=task/BUSI_finetune
```

---

## 🎯 **立即开始**

**只需一条命令**:

```bash
cd /home/guozhong/mydirectory/USFM-master && ./run_v9.sh
```

**3-5分钟后**，您将看到malignant召回率是否提升到30-38%！

如果有任何问题，请参考 `IMPROVEMENT_PLAN_V9.md` 获取详细说明。

祝训练顺利！🚀

