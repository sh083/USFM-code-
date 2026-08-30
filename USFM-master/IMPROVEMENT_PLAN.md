# BUSI分类模型改进完整方案

**基准**: V8训练 - 55.6%准确率  
**目标**: 提升malignant召回率从23%到40%+，保持总准确率≥54%

---

## 📊 **当前问题分析**

### V8性能（Epoch 13）

```
总准确率: 55.6%
benign (66):    51正确, 7→mal, 8→nor    召回率: 77% ✓✓
malignant (31): 7正确, 17→ben, 7→nor    召回率: 23% ❌ 
normal (20):    7正确, 13→ben, 0→mal    召回率: 35% ⚠️
```

**核心问题**: 
- 17个malignant被误判为benign（55%假阴性）← 最危险！
- 医学上：漏诊恶性肿瘤风险高

---

## 🎯 **改进策略（按优先级）**

---

## 🥇 **策略1: Focal Loss Gamma调整**

### 原理

Focal Loss公式: `Loss = -α(1-p)^γ * log(p)`
- γ越大，模型越关注难分类样本
- malignant是最难分类的 → 提高γ让模型更关注它

### 实施步骤

#### Step 1.1: 调整gamma（已完成）

```yaml
# configs/experiment/task/BUSI_finetune.yaml
focal_gamma: 2.5  # 从2.0提高到2.5
tag: v9_gamma_tuning
```

**预期效果**:
- malignant召回率: 23% → 30-35%
- benign召回率: 77% → 70-75%（略降）
- 总准确率: 55.6% → 53-55%

#### Step 1.2: 清除旧checkpoint并训练

```bash
cd /home/guozhong/mydirectory/USFM-master

# 清除V8的checkpoint
rm -rf outputs/2025-10-31/*/

# 启动V9训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_gamma25_$(date +%Y%m%d_%H%M%S).log
```

**训练时间**: 约3-5分钟

#### Step 1.3: 分析结果

**成功标准**:
- malignant召回率 ≥ 30%
- benign召回率 ≥ 70%
- 总准确率 ≥ 53%

**如果成功** → 尝试gamma=2.8-3.0继续优化  
**如果失败**（malignant<28% 或 总准确率<52%）→ 回退到gamma=2.0，尝试策略2

---

## 🥈 **策略2: 针对性数据增强**

### 原理

为malignant类添加更强的数据增强，增加其训练样本多样性

### 实施步骤

#### Step 2.1: 修改数据增强代码

创建针对malignant的特殊增强：

```python
# usdsgen/data/datasets.py 中修改

def build_cls_dataset(config, logger):
    # ... 现有代码 ...
    
    # 🎯 为malignant类创建更强的增强
    malignant_transforms = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((config.data.img_size, config.data.img_size)),
        # 更强的增强
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=20),  # 增加到20度
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),  # 增强
        T.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # 增强
        T.RandomResizedCrop(config.data.img_size, scale=(0.8, 1.0)),  # 新增
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
                   std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])
    
    # 创建自定义数据集，根据类别应用不同增强
    # （需要实现ClassSpecificAugmentation类）
```

#### Step 2.2: 实施类别特定增强

**选项A**: 简单方式 - 增加malignant类的采样权重

```python
# usdsgen/data/make_dataloader.py 中修改

if config.task.lower() == "cls" and use_weighted_sampler:
    # 计算权重，特别增强malignant类
    class_counts = np.bincount(targets)
    class_weights = 1.0 / class_counts
    
    # 🎯 额外增强malignant类的采样概率
    class_weights[1] = class_weights[1] * 1.5  # malignant类多采样50%
    
    sample_weights = class_weights[targets]
    sampler_train = WeightedRandomSampler(...)
```

**选项B**: 复杂方式 - 实现类别特定增强（需要较多代码修改）

**推荐**: 先尝试选项A（简单有效）

#### Step 2.3: 训练并验证

```bash
# 如果采用选项A，修改后：
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v10_enhanced_sampling_$(date +%Y%m%d_%H%M%S).log
```

---

## 🥉 **策略3: 后处理阈值调整**

### 原理

不改训练，只在预测时降低malignant的判定阈值，提高敏感度

### 实施步骤

#### Step 3.1: 修改验证和测试代码

```python
# usdsgen/trainer/cls_trainer.py 中的 validate 方法

def validate(self, data_loader):
    # ... 现有代码 ...
    
    for batch_idx, (images, target) in enumerate(data_loader):
        with torch.no_grad():
            output = self.model(images)
            
            # 🎯 后处理：调整malignant类的预测概率
            probs = torch.softmax(output, dim=1)
            
            # 方法1: 提高malignant的预测概率
            probs[:, 1] = probs[:, 1] * 1.2  # malignant类提高20%
            
            # 方法2: 降低benign对malignant的影响
            # 如果benign和malignant都较高，偏向malignant
            
            # 重新归一化
            probs = probs / probs.sum(dim=1, keepdim=True)
            
            # 重新预测
            output = probs.log()
            
        # ... 后续代码 ...
```

#### Step 3.2: 寻找最优阈值

需要在验证集上做grid search：

```python
# 创建阈值搜索脚本
best_threshold = 1.0
best_f1_malignant = 0

for threshold in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
    # 应用阈值
    adjusted_probs[:, 1] *= threshold
    # 计算malignant的F1 score
    # 选择最佳threshold
```

**优点**: 不需要重新训练  
**缺点**: 改进幅度有限（预期+5-10%）

---

## 🏆 **策略4: 集成学习（终极方案）**

### 原理

训练多个模型，投票决策，提高鲁棒性

### 实施步骤

#### Step 4.1: 训练多个V8变体

```bash
# 模型1: V8原始（gamma=2.0）
python main.py experiment=task/BUSI_finetune seed=42 train.tag=v8_ensemble_seed42 train.focal_gamma=2.0

# 模型2: 高gamma（gamma=2.5）
python main.py experiment=task/BUSI_finetune seed=42 train.tag=v8_ensemble_gamma25 train.focal_gamma=2.5

# 模型3: 不同随机种子（gamma=2.0）
python main.py experiment=task/BUSI_finetune seed=123 train.tag=v8_ensemble_seed123 train.focal_gamma=2.0

# 模型4: 不同学习率（lr=8e-5）
python main.py experiment=task/BUSI_finetune seed=42 train.tag=v8_ensemble_lr8e5 train.base_lr=8e-5 train.lr=8e-5

# 模型5: 高gamma+不同种子
python main.py experiment=task/BUSI_finetune seed=456 train.tag=v8_ensemble_gamma25_seed456 train.focal_gamma=2.5
```

#### Step 4.2: 实现集成预测

```python
# 创建集成预测脚本 ensemble_predict.py

import torch
from glob import glob

# 加载所有模型
model_paths = glob("outputs/**/best_ckpt.pth")
models = [load_model(path) for path in model_paths]

# 集成预测
def ensemble_predict(images):
    all_probs = []
    for model in models:
        with torch.no_grad():
            output = model(images)
            probs = torch.softmax(output, dim=1)
            all_probs.append(probs)
    
    # 平均概率
    avg_probs = torch.stack(all_probs).mean(dim=0)
    predictions = avg_probs.argmax(dim=1)
    return predictions
```

**预期效果**:
- malignant召回率: 23% → 35-40%
- 总准确率: 55.6% → 56-58%

**缺点**: 需要训练5个模型，时间成本高（15-25分钟）

---

## 📅 **完整实施时间表**

### 第1天: Gamma调优（最快，推荐先做）

```bash
# 9:00-9:05 修改配置
# 已完成：gamma 2.0 → 2.5

# 9:05-9:10 启动V9训练
cd /home/guozhong/mydirectory/USFM-master
rm -rf outputs/2025-10-31/*/
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_$(date +%Y%m%d_%H%M%S).log

# 9:10-9:15 等待训练完成（约3-5分钟）

# 9:15-9:20 分析结果
# - 查看Epoch 13左右的混淆矩阵
# - 对比malignant召回率是否提升

# 如果成功（mal≥30%）:
#   → 尝试gamma=2.8-3.0
# 如果失败（mal<28%）:
#   → 回退gamma=2.0，准备策略2
```

### 第2天: 数据增强优化（如果策略1效果不佳）

```bash
# 10:00-10:30 修改采样权重代码
# 编辑 usdsgen/data/make_dataloader.py
# 增加 class_weights[1] *= 1.5

# 10:30-10:35 启动V10训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v10_$(date +%Y%m%d_%H%M%S).log

# 10:35-10:45 分析结果
```

### 第3天: 后处理优化（如果需要微调）

```bash
# 11:00-12:00 实现阈值调整
# 修改 cls_trainer.py 的 validate 方法
# 在验证集上搜索最优阈值

# 12:00-12:30 测试不同阈值效果
```

### 第4天: 集成学习（终极方案，如果有时间）

```bash
# 下午 训练5个模型变体
# 每个模型3-5分钟，共15-25分钟

# 傍晚 实现集成预测
# 测试集成效果
```

---

## 🎯 **推荐实施路线**

### 路线A: 快速优化（推荐）

1. **今天**: V9 (gamma=2.5) - 5分钟
2. **明天**: 根据V9结果决定：
   - 如果好 → 尝试gamma=2.8
   - 如果不好 → 尝试策略2（增强采样）
3. **后天**: 微调 + 总结

**预期**: 2-3天内将malignant召回率提升到30-35%

### 路线B: 全面优化（如果时间充裕）

1. V9 (gamma=2.5)
2. V10 (增强采样)
3. V11 (gamma=2.8 + 增强采样)
4. V12-V16 (集成学习)
5. 后处理阈值微调

**预期**: 1周内将malignant召回率提升到35-42%

---

## ✅ **成功标准**

### 最低目标（必须达到）

- malignant召回率 ≥ 30%
- benign召回率 ≥ 70%
- 总准确率 ≥ 53%

### 理想目标

- malignant召回率 ≥ 35%
- benign召回率 ≥ 73%
- 总准确率 ≥ 55%

### 完美目标

- malignant召回率 ≥ 40%
- benign召回率 ≥ 75%
- 总准确率 ≥ 56%

---

## ⚠️ **注意事项**

### 禁止事项

❌ **不要修改alpha权重**！
- V8的 [0.316, 0.303, 0.381] 是最优平衡
- 任何改动都会破坏三类平衡（V4-V7的教训）

❌ **不要大幅调整学习率**
- 当前1e-4已是最优
- 改动会影响收敛

❌ **不要移除数据增强**
- 当前增强是必要的

### 安全原则

✅ **每次只改一个参数**
✅ **保留每次训练的日志**
✅ **对比V8基准性能**
✅ **如果总准确率<52%，立即回退**

---

## 📊 **实验记录模板**

### V9实验记录

```
日期: 2025-10-31
版本: V9
改动: focal_gamma 2.0 → 2.5
训练时间: __ 分钟
最佳Epoch: __

结果:
- 总准确率: __%
- benign召回率: __%
- malignant召回率: __%
- normal召回率: __%

混淆矩阵:
[
  benign预测结果
  malignant预测结果
  normal预测结果
]

结论:
- malignant召回率变化: 23% → __%（变化___%)
- 是否成功: 是/否
- 下一步: ___
```

---

## 🚀 **立即开始！**

### 现在就执行V9训练

```bash
cd /home/guozhong/mydirectory/USFM-master

# 清除V8的checkpoint
rm -rf outputs/2025-10-31/*/

# 启动V9训练（gamma=2.5）
python main.py experiment=task/BUSI_finetune 2>&1 | tee training_v9_gamma25_$(date +%Y%m%d_%H%M%S).log
```

### 监控要点

**Epoch 10-15**: 观察malignant召回率
- 如果≥28% → 正确方向 ✓
- 如果<25% → 效果不明显 ⚠️

**Epoch 13左右**: 预期达到最佳
- 目标: mal≥30%, ben≥70%, total≥53%

### 等待结果后报告

训练完成后，请提供：
1. 最佳epoch的混淆矩阵
2. 三类召回率
3. 总准确率

我将根据结果指导下一步！🎯

