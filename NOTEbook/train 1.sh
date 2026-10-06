#1.三分类6 2 2 
 代码：python3 split_dataset_3class_stratified.py
 划分信息已保存: datasets/heart_split/split_info.txt

 #2.文件train_heart_3class.py
conda run -n USFM python3 -u train_heart_3class.py
训练结果：train_log_3class_20260314_183631.log
结果：
📊 测试集评估
🎯 最终测试结果:
  总体准确率 (Accuracy):     0.5949 (59.49%)
  宏平均精确率 (Precision):  0.6141
  宏平均召回率 (Recall):     0.6060
  宏平均 F1-Score:           0.6069
📈 每个类别的召回率 (Sensitivity/Recall):
  正常 (Normal):            0.6740 (67.40%)
  简单先心病 (Simple):      0.4952 (49.52%)
  复杂先心病 (Complex):     0.6489 (64.89%)
🎯 每个类别的精确率 (Precision/PPV):
  正常 (Normal):            0.7459 (74.59%)
  简单先心病 (Simple):      0.5625 (56.25%)
  复杂先心病 (Complex):     0.5341 (53.41%)

结果分析：
📊 当前结果分析
测试集性能总览
指标	值	评价
Overall Accuracy	59.49%	⚠️ 偏低
Macro F1	0.6069	⚠️ 中等
Normal Recall	67.40%	✅ 尚可
Simple Recall	49.52%	❌ 最差，严重不足
Complex Recall	64.89%	✅ 尚可

核心问题诊断
问题1：Simple类识别率严重不足（~50%）
从混淆矩阵看：
真实Simple → 预测Normal:  450  (10.2%)  ← 误判为正常
真实Simple → 预测Simple: 2200  (49.5%)  ← 正确
真实Simple → 预测Complex: 1793 (40.4%)  ← 大量误判为复杂
Simple类被大量误判为Complex，说明 Simple与Complex特征边界模糊，模型难以区分。

问题2：训练过拟合明显
从日志可以看到：
Epoch 41 时训练集 Acc = 74.55%，但验证集 F1 仅 0.6188
最终 Epoch 61 训练集 Acc = 80.71%，验证集 F1 0.6057（反而下降）
训练/验证 gap 很大，过拟合导致泛化差

问题3：验证集F1震荡严重
验证集F1在0.50~0.62之间反复震荡，说明学习率偏高或批次噪声大。

🔧 改进方案（按优先级排列）
方案1：解决Simple/Complex混淆问题（最关键）
在 train_heart_3class.py 中为Simple类增加权重：
# 在 main() 函数中修改损失函数
# 数据虽然数量均衡，但难度不均衡，Simple最难
class_weights = torch.tensor([1.0, 1.5, 1.0], device=device)  # 提升Simple权重
criterion = nn.CrossEntropyLoss(weight=class_weights)

方案2：降低学习率 + 学习率预热
# 修改 config 和 optimizer
config = {
    # ...existing code...
    'base_lr': 1e-5,          # 从 3e-5 降低到 1e-5
    'warmup_epochs': 5,        # 添加预热
    'weight_decay': 0.02,      # 适当增大正则化
    # ...existing code...
}

# 使用余弦退火替代 ReduceLROnPlateau
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=config['num_epochs'], eta_min=1e-7
)

方案3：增强数据增强（缓解过拟合）
def get_transforms(img_size=224, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, 
                saturation=0.2, hue=0.1
            ),
            transforms.RandomGrayscale(p=0.1),
            # 添加 MixUp 或 Cutout 效果
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.1)),  # Cutout
        ])
    # ...existing code...

方案4：使用 Label Smoothing（提升泛化）
class_weights = torch.tensor([1.0, 1.5, 1.0], device=device)
criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.1  # 防止过拟合，提升泛化
)

方案5：使用 Focal Loss（聚焦难分类的Simple样本）
class FocalLoss(nn.Module):
    """聚焦 Simple 类的难分样本"""
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha = alpha  # [1.0, 1.5, 1.0]
        self.gamma = gamma
        self.smoothing = label_smoothing

    def forward(self, inputs, targets):
        # Label smoothing
        n_classes = inputs.size(1)
        smooth_targets = torch.full_like(
            inputs, self.smoothing / (n_classes - 1)
        )
        smooth_targets.scatter_(1, targets.unsqueeze(1), 
                                1.0 - self.smoothing)
        
        log_prob = F.log_softmax(inputs, dim=1)
        prob = torch.exp(log_prob)
        
        # Focal weight
        focal_weight = (1 - prob) ** self.gamma
        
        loss = -(focal_weight * smooth_targets * log_prob).sum(dim=1)
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss
        
        return loss.mean()

# 在 main() 中使用:
alpha = torch.tensor([1.0, 1.5, 1.0], device=device)
criterion = FocalLoss(alpha=alpha, gamma=2.0, label_smoothing=0.1)

📋 推荐行动计划
核心目标: 将 Simple Recall 从 49.5% 提升到 60%+，这是整体性能提升的关键瓶颈。
优先级1（最快见效）：
  ✅ 加 class_weights=[1.0, 1.5, 1.0] + label_smoothing=0.1
  ✅ 降低 base_lr: 3e-5 → 1e-5
  预期收益: Simple Recall 49% → 58%+

优先级2（防过拟合）：
  ✅ 增强数据增强（RandomErasing, ColorJitter）
  ✅ 增大 weight_decay: 0.01 → 0.02
  预期收益: 减小训练/验证 gap

优先级3（进阶）：
  ✅ 换 Focal Loss (gamma=2.0, alpha=[1.0,1.5,1.0])
  ✅ 换 CosineAnnealingLR
  预期收益: Overall F1 0.60 → 0.65+ 


  #3.执行上文优先级1（最快见效）：
  ✅ 加 class_weights=[1.0, 1.5, 1.0] + label_smoothing=0.1
  ✅ 降低 base_lr: 3e-5 → 1e-5
  预期收益: Simple Recall 49% → 58%+
  📝 关键改进总结
改进项	位置	修改内容	作用
learning rate	第 368 行	3e-5 → 1e-5	稳定验证集F1剧烈震荡（0.50~0.62）
class_weights	第 400-404 行	新增 [1.0, 1.5, 1.0]	提升Simple类权重1.5倍，缓解Simple→Complex误判
label_smoothing	第 400-404 行	新增 0.1	防止过拟合（训练Acc 80% vs 验证F1 60%）
日志说明	第 380 行	更新配置说明	记录优先级1改进内容

训练：conda run -n USFM python3 -u train_heart_3class.py
结果：🎯 最终测试结果:
  总体准确率 (Accuracy):     0.5971 (59.71%)
  宏平均精确率 (Precision):  0.6162
  宏平均召回率 (Recall):     0.6028
  宏平均 F1-Score:           0.6083
📈 每个类别的召回率 (Sensitivity/Recall):
  正常 (Normal):            0.6830 (68.30%)
  简单先心病 (Simple):      0.6050 (60.50%)
  复杂先心病 (Complex):     0.5203 (52.03%)
🎯 每个类别的精确率 (Precision/PPV):
  正常 (Normal):            0.7541 (75.41%)
  简单先心病 (Simple):      0.5463 (54.63%)
  复杂先心病 (Complex):     0.5482 (54.82%)

  📊 最新训练结果深度分析
🔄 三次实验对比
指标	原始(无权重)	优先级1(权重+平滑)	变化趋势
Overall Accuracy	59.49%	59.71%	→ 持平
Macro F1	0.6069	0.6083	→ 持平
Normal Recall	67.40%	68.30%	✅ +0.9%
Simple Recall	49.52%	60.50%	✅ +11.0%
Complex Recall	64.89%	52.03%	❌ -12.9%
Normal Precision	74.59%	75.41%	✅ +0.8%
Simple Precision	56.25%	54.63%	❌ -1.6%
Complex Precision	53.41%	54.82%	✅ +1.4%

 #4 最优先执行：增强数据增强 + Focal Loss + 更大图像尺寸
 V2 改进总结
改进项	     V1	                     V2	              预期效果
损失函数	CrossEntropyLoss	FocalLoss(γ=2.0)	     自动聚焦难分样本
类别权重	[1.0, 1.5, 1.0]	    [1.0, 1.5, 1.2]	    Complex权重补偿
图像尺寸	 224×224	                384×384	       保留更多心脏细节
Mixup	     无                      	α=0.4	          增强边界学习
数据增强	   弱	  RandomCrop+Erasing+强ColorJitter	   减少过拟合
注意力	     仅通道	                     通道+空间	    聚焦关键区域
分类器	  3层(512→256→3)	    4层(1024→512→256→3)	     更强表达能力
优化器	  Adam(2层lr)	           AdamW(7层分层lr) 	     精细控制backbone微调
调度器 ReduceLROnPlateau	  CosineAnnealingWarmRestarts  避免局部最优
学习率	     1e-5	                     5e-6	             更稳定
weight_decay 0.01	                    0.02	            更强正则化
梯度裁剪	   无	                   max_norm=1.0	          训练稳定

训练：conda run -n USFM python3 -u train_heart_3class.py
结果train_log_3class_v2_20260315_120249.log







#5 train_heart_sci_level.py
训练：conda run -n USFM python3 -u train_heart_sci_level.py
结果不不好，结果train_log_sci_20260315_134007.log
备份成train_heart_sci_level.py 1
📊 深度问题诊断
🔍 结果分析：灾难性的级联错误传播
Stage 1 单独性能:  Acc=84.8%, F1=0.794  ← 还不错
Stage 2 单独性能:  Acc=63.9%, F1=0.639  ← 一般
级联后最终性能:    Acc=41.4%, F1=0.347  ← 崩溃！
根本原因：Stage 2 训练时 backbone 被破坏了
真实Simple  → 预测Normal: 3417 (76.9%)  ← 几乎全部被误判为Normal！
真实Complex → 预测Normal: 1982 (51.9%)  ← 一半被误判为Normal！
预测Simple:  总共只有4个！
看混淆矩阵：
真实Simple  → 预测Normal: 3417 (76.9%)  ← 几乎全部被误判为Normal！
真实Complex → 预测Normal: 1982 (51.9%)  ← 一半被误判为Normal！
预测Simple:  总共只有4个！
这说明 Stage 2 训练 diagnosis_head 时，backbone 的权重也被更新了，导致 Stage 1 学好的 screening 能力被覆盖，同时 Stage 2 的 diagnosis_head 也没学好。

🔬 3个致命BUG
BUG	、原因	、后果
1. Stage 2 破坏了 Stage 1 的 backbone	、两个阶段共享backbone，Stage 2 训练时backbone被重新调整	、Screening能力丢失
2. Stage 2 加载best_diagnosis.pth覆盖了screening权重、	model.load_state_dict 加载的是 Stage 2 训练末期的完整模型	、Stage 1 的 screening_head 权重被覆盖
3. 级联推理时 screening 概率极度偏向 Normal	、backbone 已被 Stage 2 破坏，对所有输入都倾向输出 Normal	、Simple Recall=0.0%


#6 train_heart_sci_level.py 修改 （V2）
核心改动：
1、Stage 2 冻结 backbone，只训练 diagnosis_head
2、分别保存/加载两个阶段的权重，推理时合并
3、加入 backbone 冻结→解冻的渐进式微调
4、Stage 2 使用更激进的学习率和更长的训练
训练：conda run -n USFM python3 -u train_heart_sci_level.py
V1 → V2 核心修复对比
问题	      V1 (崩溃)                                                 	V2 (修复)
Backbone 共享	单个 backbone 被两个阶段共享，Stage 2 训练破坏 Stage 1	✅ 双独立 backbone，互不干扰
权重覆盖	load_state_dict 全量加载覆盖两个 head	                     ✅ 各阶段独立保存/加载
Stage 2 学习能力	backbone+head 同时训练，难收敛	                   ✅ 渐进式解冻：先只训深层→逐步解冻
级联推理	用被破坏的单一模型	                                       ✅ 两个独立最佳模型分别推理
Simple Recall	0.0% (灾难)	                                       预期 60%+
渐进式解冻策略图解
Phase 1 (30 epochs): 🧊🧊🧊🧊 layer1-2 冻结, 🔥 layer3+4+CBAM+Head 训练
                      让 head 先学会基本的 Simple/Complex 区分

Phase 2 (30 epochs): 🧊🧊🧊 layer1 冻结, 🔥 layer2+3+4+CBAM+Head 训练  
                      逐步让中层特征适应 CHD 细分任务

Phase 3 (40 epochs): 🔥🔥🔥🔥 全部解冻, 全局微调
                      端到端精调，学习率更低防止灾难性遗忘

结果差：保存至train_log_sci_v2_20260316_184009.log
根本问题诊断
Stage 2 的 AUC 只有 0.6457，这意味着 Simple 和 Complex 在当前特征空间下几乎不可分！
从 Stage 2 训练日志看到：
Epoch 1-5：训练极不稳定，Recall 在 0~100% 之间剧烈震荡
最佳 F1 仅 0.6042（Epoch 27），训练 Acc 也只有 56%
训练集自身都学不好（Acc 56%），说明不是过拟合问题，而是特征不够区分
为什么两阶段方法在这里不好
错误级联放大：Stage 1 误判 32.8% 的 Normal 为 Abnormal → 污染 Stage 2 输入
Stage 2 数据更少：只用 Simple+Complex，丢失了 Normal 作为"锚点"的对比信息
Simple vs Complex 本身就是最难的边界：单独训练反而丢失上下文
关键结论
直接三分类 > 两阶段分级，因为：
三分类让模型同时看到三个类的对比关系
Normal 数据帮助模型学习"什么不是异常"，间接提升 Simple/Complex 的区分
避免错误级联

#7进行三分类
训练：conda run -n USFM python3 -u train_heart_sci_level.py
🔧 全新改进方案：V3 三分类增强版
核心改动：
放弃两阶段，回归三分类（避免级联错误）
更大的模型：增加特征维度和分类头容量
对比学习辅助损失：拉开 Simple 和 Complex 的特征距离
病人级聚合：同一病人的多帧投票
更强的数据增强 + 更低的学习率
可选择是否使用 USFM 预训练（添加 ImageNet 对比实验）

📊 V3 结果深度分析
进步对比
版本	帧级 Acc	帧级 F1	帧级 AUC	Simple Recall	Complex Recall	病人级 Acc
V1 两阶段	41.4%	0.347	0.685	0.0%	48.0%	—
V2 两阶段	—	—	—	—	—	—
V3 三分类	63.1%	0.642	0.809	58.8%	60.6%	72.6%
V3 相比 V1 大幅提升！但仍有两个核心问题：

🔍 关键问题诊断
问题1: Simple↔Complex 互相混淆严重
真实Simple  → 预测Complex: 1319 (29.7%)   ← 大量误判
真实Complex → 预测Simple:  1297 (34.0%)   ← 大量误判
Simple 和 Complex 之间的误判占了总错误的 72%。

问题2: 训练曲线分析
训练集 Acc: 76.2% (Epoch 120)
验证集 Acc: 63.1% (最佳 Epoch 113)
差距: 13.1%  ← 存在过拟合

问题3: 验证曲线震荡剧烈
Epoch 29: F1=0.6197 → Epoch 30: F1=0.4910 → Epoch 31: F1=0.3656
F1 在 0.35~0.65 之间剧烈震荡，说明学习率太大或batch内类别分布不均。

#8 v4
V4 改进方案
问题	               V3 原因	                   V4 修复
Simple↔Complex混淆	特征空间重叠	         类别感知采样器 + 更强SupCon
训练震荡	             batch内类别不均	   BalancedBatchSampler 每batch 3类均匀
过拟合	                 正则化不足	        更强Dropout + 更多数据增强
学习率	             base_lr=3e-5偏大	       1e-5 + 更长warmup(10ep)
模型选择	                 只看F1	            综合 F1 + min(class_recall)
测试评估	                 单次推理	             TTA 5次增强投票
conda run -n USFM python3 -u train_heart_sci_level.py
结果：极差无比。




#9.v5（1）
方案: V3 架构 + ROI 裁剪预处理
分两步：

先运行 ROI 预处理脚本 → 生成清理后的数据集
用 V3 架构 + 调优参数 在清理后数据上训练

datasets/heart_split_roi


#10.v5
conda run -n USFM python3 -u train_heart_sci_level.py



#11.v6
conda run -n USFM python3 -u train_heart_sci_level.py

#12.v7
conda run -n USFM python3 -u train_heart_sci_level.py

#13.v8
conda run -n USFM python3 -u train_heart_sci_level.py
  Epoch 69/150 (lr=1.81e-05)
  训练 - Loss: 0.6773 (cls:0.5137, con:1.0904), Acc: 0.7473
  验证 - Acc: 0.6496, F1: 0.6619, AUC: 0.8223
  Recall:    Normal=0.8003, Simple=0.5844, Complex=0.6095
  Precision: Normal=0.7720, Simple=0.6168, Complex=0.5901
  🏥 病人级: Acc=0.7360, F1=0.7374
  ✅ 保存最佳模型 (F1: 0.6619)
 

#14.v9
conda run -n USFM python3 -u train_heart_sci_level.py
nohup conda run -n USFM python3 -u train_heart_sci_level.py > train_log_3class_v9_20260322 2>&1 &

#15、v9.5
nohup conda run -n USFM python3 -u train_heart_sci_level.py 9.5 > train_log_3class_v9.5_20260323 2>&1 &

#15、v10mil
nohup conda run -n USFM python3 -u train_heart_sci_level.py > train_log_3class_v10_20260323 2>&1 &


#16.v10
python3 -u train_heart_sci_level.py 2>&1 | tee train_v10_output.log
#v11
python3 -u train_heart_sci_level.py 2>&1 | tee train_v11_output.log
#12
python3 -u train_heart_sci_level.py 2>&1 | tee train_v12_output.log
    [resnet50_seed2026] Epoch 72/150 (lr=1.71e-05)
    训练 Loss=0.7061, Acc=0.7516
    验证 F1=0.6628, Acc=0.6490, AUC=0.8222
    Recall: N=0.758, S=0.573, C=0.654
    ✅ 新最佳 F1=0.6628


    [resnet50_seed2026] Epoch 127/150 (lr=2.08e-06)
    训练 Loss=0.6454, Acc=0.8069CUDA_VISIBLE_DEVICES=2 python3 -u train_heart_sci_level.py 2>&1 | tee train_v14_output.log
    验证 F1=0.6674, Acc=0.6556, AUC=0.8209
    Recall: N=0.796, S=0.631, C=0.577
    ✅ 新最佳 F1=0.6674

#12又一次

#13
python3 -u train_heart_sci_level.py 2>&1 | tee train_v13_output.log
换显卡： CUDA_VISIBLE_DEVICES=1 python3 -u train_heart_sci_level.py 2>&1 | tee train_v13_output.log

#14
CUDA_VISIBLE_DEVICES=1 python3 -u train_heart_sci_level.py 2>&1 | tee train_v14_output.log
换显卡。CUDA_VISIBLE_DEVICES=2 python3 -u train_heart_sci_level.py 2>&1 | tee train_v14_output.log
#15
CUDA_VISIBLE_DEVICES=2 python3 -u train_heart_sci_level.py 2>&1 | tee train_v15_output.log

#16.增加数据到700，heart 2、heart_split 2，
未修改 split_dataset_3class_stratified usual.py
已修改 split_dataset_3class_stratified.py

跑v13用700
cd /home/guozhong/mydirectory/USFM-master
source /home/guozhong/mydirectory/.venv/bin/activate
CUDA_VISIBLE_DEVICES=3 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_data_output.log

#17.跑v12用700
cd /home/guozhong/mydirectory/USFM-master
source /home/guozhong/mydirectory/.venv/bin/activate
CUDA_VISIBLE_DEVICES=1 python3 -u "train_heart_sci_level.py 12" 2>&1 | tee train_v12_new_data_output.log

#18.跑v13用700。 （v13稍作修改，原始在13 ori中）
cd /home/guozhong/mydirectory/USFM-master
source /home/guozhong/mydirectory/.venv/bin/activate
CUDA_VISIBLE_DEVICES=3 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_data_output.log

#19.新的v12训练
cd /home/data/t180639/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=1 python3 -u retrain_convnext_700.py 2>&1 | tee retrain_convnext_700_output.log

#v13修改：train_heart_sci_level.py  13 new

#20 用nohup进行训练
CUDA_VISIBLE_DEVICES=1 nohup python retrain_convnext_700.py > retrain_convnext_700_output.log 2>&1 &
tail -f retrain_convnext_700_output.log 跟踪进度

#21
# 进入 tmux 
tmux attach -t train || tmux new -t train

# 使用 nohup + tee 双重保险启动
nohup python3 -u retrain_convnext_700.py 2>&1 | tee -a train_final.log &

#22.集成修改
batch_size 改成 2，num_workers 改成 0
nohup python3 -u retrain_convnext_700.py 2>&1 | tee -a retrain_convnext_700_eval.log &

# 23进行v13训练
cd /home/data/t180639/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=1 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_output.log

#24.进行v13训练
cd /home/data/t180639/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_output-2.log

#25.进行v12 opus新训练
CUDA_VISIBLE_DEVICES=1 nohup python retrain_convnext_700.py > retrain_convnext_700_output.log 2>&1 &
tail -f retrain_convnext_700_output.log

#26.
train_heart_sci_level- v13before debug.py 13为最后v13结果debug前的脚本
retrain_convnext_700 ori.py。为最后v12结果debug前的脚本

retrain_convnext_700.py v12debug后的脚本

#27.进行v13训练
cd /home/data/t180639/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_output-3.log

#28.进行v13训练修改日志命名
source /home/guozhong/mydirectory/.venv/bin/activate && CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level.py 13" 2>&1 | tee train_v13_new_output-3.log

#29.修改v13debug后第一个脚本名字为train_heart_sci_level 1.py 13
train_log_3class_v13_clean_20260611_205410.log 为训练结果

#30.剔除不良模型（失败，放弃）
conda run -n USFM python train_heart_sci_level_v13.py > train_v13_ensemble_test.log 2>&1 &

#31.进行v14训练（codex）
CUDA_VISIBLE_DEVICES=2 python3 train_heart_sci_level_v14_simple_recall.py --num_epochs 1 --effnet_seeds 42
开始训练；
cd /home/data/t180639/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level_v14_simple_recall.py" 2>&1 | tee train_v14_new_output-1.log

#32
cd /home/guozhong/mydirectory/USFM-master
python3 make_v14_resume.py

cd /home/data/t180639/mydirectory/USFM-master

cd /home/data/t180639/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level_v14_simple_recall_resume.py" \
  --resume_dir checkpoints/heart_3class_v14_simple_recall_20260615_232624 \
  --resume_effnet \
  2>&1 | tee train_v14_resume_20260619_output.log

  #33.v15
  cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=2 python3 -u "train_heart_sci_level_v15_balanced_sc_resume.py" \
  2>&1 | tee train_v15_balanced_sc_output.log

  #34 v13复现
  cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=0 python3 -u "train_heart_sci_level_v13_repro_clean.py" \
  2>&1 | tee train_v13_repro_clean_output.log

  #35 v13复现后进一步分析
 生成了 /home/guozhong/mydirectory/USFM-master/analyze_v13_repro_clean_paper.py

 #36 Grad-CAM + 错误病例可视化代码
 /home/guozhong/mydirectory/USFM-master/generate_v13_gradcam_cases.py

 #37帮你生成 evaluate_v13_occlusion_sensitivity.py，专门测试遮挡右侧缩略图、顶部文字、边缘标尺后，patient-level F1/AUC 是否变化。
 
 #先跑无 TTA 快速版，判断趋势：
 cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=0 nohup /home/guozhong/miniconda3/envs/USFM/bin/python -u \
  evaluate_v13_occlusion_sensitivity.py \
  --no_tta \
  --batch_size 24 \
  --num_workers 4 \
  > occlusion_no_tta.log 2>&1 &

  实时刷新：tail -f occlusion_no_tta.log

  #如果无 TTA 结果显示某些遮挡明显影响性能，再跑完整 TTA：
  cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=1 nohup /home/guozhong/miniconda3/envs/USFM/bin/python -u \
  evaluate_v13_occlusion_sensitivity.py \
  --batch_size 6 \
  --num_workers 4 \
  > occlusion_full_tta.log 2>&1 &

  实时刷新：tail -f occlusion_full_tta.log

  #38。原图、遮挡 top+right、遮挡所有 UI 边缘、裁剪主超声区域、裁剪去 UI 后再评估。
  生成/home/guozhong/mydirectory/USFM-master/evaluate_v13_clean_crop_or_mask.py
 cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=1 /home/guozhong/miniconda3/envs/USFM/bin/python -u \
  evaluate_v13_clean_crop_or_mask.py \
  --batch_size 8 \
  --num_workers 4 \
  2>&1 | tee clean_crop_or_mask_full_tta.log

  #39 生成图新的v13重训
  cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=2 /home/guozhong/miniconda3/envs/USFM/bin/python -u train_heart_sci_level_v13_retrain_curves.py 2>&1 | tee train_v13_retrain_curves_output.log

#40 700中4个模型集成
cd /home/guozhong/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=0 python3 -u evaluate_v13_700_only_ensemble.py 2>&1 | tee eval_v13_700_only_ensemble_output.log
生成  ls -lt eval_log_3class_v13_700_only_ensemble_*.log | head
     ls -lt checkpoints/heart_3class_v13_700_only_ensemble_*

#41 convernext的5个模型训练
cd /home/guozhong/mydirectory/USFM-master
CUDA_VISIBLE_DEVICES=0 python3 -u train_heart_sci_level_v16_convnext_b_only.py 2>&1 | tee train_v16_convnext_b_only_output.log

#42.训练中断，断点续训
cd /home/guozhong/mydirectory/USFM-master

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=0 /home/guozhong/miniconda3/envs/USFM/bin/python -u train_heart_sci_level_v16_convnext_b_only.py \
  --resume_dir checkpoints/heart_3class_v16_convnext_b_only_20260704_103220 \
  2>&1 | tee train_v16_convnext_b_only_resume_20260712_bs8.log

  #43用/home/guozhong/mydirectory/USFM-master/train_heart_sci_level_v12_deidentified_full_fan_v4_clean_from_scratch.py进行v12的训练
cd /home/guozhong/mydirectory/USFM-master

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=1 \
/home/guozhong/miniconda3/envs/USFM/bin/python -u \
train_heart_sci_level_v12_deidentified_full_fan_v4_clean_from_scratch.py \
2>&1 | tee v12_deid_full_fan_v4_clean_output.log

/home/guozhong/mydirectory/USFM-master/train_log_3class_v12_deid_full_fan_v4_clean_scratch_20260723_100204.log


#44.43中断了，进行重续
cd /home/guozhong/mydirectory/USFM-master

source /home/guozhong/miniconda3/etc/profile.d/conda.sh
conda activate USFM

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=1 python -u \
train_heart_sci_level_v12_deidentified_full_fan_v4_clean_from_scratch_resume.py \
--resume_dir \
checkpoints/heart_3class_v12_deid_full_fan_v4_clean_scratch_20260723_100204 \
--resume_patience 0 \
2>&1 | tee train_v12_deid_clean_resume_20260730.log

/home/guozhong/mydirectory/USFM-master/train_log_3class_v12_deid_full_fan_v4_clean_scratch_resume_20260730_232322.log

#45.进行v12repo的训练在0

/home/guozhong/mydirectory/USFM-master/train_v12_repro_deid_seed42_bs3_wandb.log

#46.进行v18的训练在1
CUDA_VISIBLE_DEVICES=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/guozhong/miniconda3/envs/USFM/bin/python -u \
train_heart_sci_level_v18_deid_convnext_hierarchical_mil.py \
  --profile paper_v18 \
  --mode frame \
  --seeds 42 \
  --img_size 448 \
  --workers 4 \
  --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_deidentified_top_only_2d_color_refined_v2 \
  --run_dir checkpoints/heart_3class_v18_refined_v2_frame448_gpu1_seed42 \
  --wandb_mode online \
  --wandb_project fetal-echo-3class \
  --wandb_group v18_refined_v2_frame448 \
  --wandb_log_artifacts \
  2>&1 | tee train_v18_refined_v2_frame448_gpu1_seed42.log



  #48.数据重新划分后进行v18.1的训练
  cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/guozhong/miniconda3/envs/USFM/bin/python -u \
train_heart_sci_level_v18_1_deid_convnext_hierarchical_mil.py \
  --profile paper_v18_1 \
  --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
  --mode frame \
  --seeds 42 \
  --workers 4 \
  --run_dir checkpoints/heart_3class_v18_1_patient_grouped_clean_seed42 \
  --wandb_mode online \
  --wandb_entity sh2002083-zhengzhou-university \
  --wandb_group v18_1_patient_grouped_clean \
  2>&1 | tee train_v18_1_patient_grouped_clean_seed42.log

  #49.进行三种子的训练在1
cd /home/guozhong/mydirectory/USFM-master

CUDA_VISIBLE_DEVICES=1 nohup python3 -u \
train_heart_sci_level_v18_1_deid_convnext_hierarchical_mil.py \
--profile paper_v18_1 \
--data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
--mode frame \
--seeds 123 2026 \
--run_dir checkpoints/heart_3class_v18_1_patient_grouped_clean_seeds123_2026 \
--wandb_mode online \
2>&1 | tee train_v18_1_patient_grouped_clean_seeds123_2026.log

#50.进行v18.2的训练在0
/home/guozhong/mydirectory/USFM-master/train_heart_sci_level_v18_2_deid_convnext_hierarchical_mil.py
set -o pipefail

CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/guozhong/miniconda3/envs/USFM/bin/python -u \
train_heart_sci_level_v18_2_deid_convnext_hierarchical_mil.py \
--profile paper_v18_2 \
--mode frame \
--architecture cbam \
--img_size 448 \
--seeds 42 \
--data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
--run_dir checkpoints/heart_3class_v18_2_patient_grouped_clean_frame448_gpu0_seed42 \
--workers 4 \
--wandb_mode online \
--wandb_project fetal-echo-3class \
--wandb_entity sh2002083-zhengzhou-university \
--wandb_group v18_2_patient_grouped_clean_frame448 \
--wandb_tags v18.2 grouped_clean frame448 seed42 \
--wandb_log_artifacts \
2>&1 | tee train_v18_2_patient_grouped_clean_frame448_gpu0_seed42.log


#v18.4重训用数据改善后调试run_name="heart_v18_4_frame448_focal_seed42_retrain_$(date +%Y%m%d_%H%M%S)"
set -o pipefail

CUDA_VISIBLE_DEVICES=0 \
/home/guozhong/miniconda3/envs/USFM/bin/python -u \
train_heart_sci_level_v18_4_frame_generalization.py \
  --profile paper_v18_2 \
  --mode frame \
  --architecture cbam \
  --img_size 448 \
  --data_dir "/home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1" \
  --loss_type focal \
  --focal_gamma 1 \
  --label_smoothing 0.05 \
  --class_weights 1 1.05 1.05 \
  --frames_per_patient_epoch 8 \
  --batch_size 2 \
  --eval_batch_size 4 \
  --grad_accum 4 \
  --workers 4 \
  --encoder_lr 0.00001 \
  --head_lr 0.0001 \
  --weight_decay 0.0001 \
  --ema_decay 0.999 \
  --hierarchical_weight 0.2 \
  --hierarchical_consistency_weight 0.05 \
  --complexity_class_weights 1 1.1 \
  --hierarchical_fusion_weight 0.25 \
  --validation_fusion_weights 0 0.1 0.25 0.5 \
  --epochs 100 \
  --patience 18 \
  --seeds 42 \
  --run_dir "checkpoints/$run_name" \
  --wandb_mode online \
  --wandb_project fetal-echo-3class \
  --wandb_entity sh2002083-zhengzhou-university \
  --wandb_group v18_4_frame_retrain \
  2>&1 | tee "train_${run_name}.log"

  #52.多种子v18.4训练
cd /home/guozhong/mydirectory/USFM-master

nohup bash run_core_experiments.sh \
  > "core_experiments_$(date +%Y%m%d_%H%M%S).log" \
  2>&1 < /dev/null &

echo $!



  #53.三种集训练
  cd /home/guozhong/mydirectory/USFM-master

EVAL_RUN=/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_frame448_focal_seed42_retrain_20260912_223420
EVAL_OUT="$EVAL_RUN/eval_train_val_$(date +%Y%m%d_%H%M%S)"

CUDA_VISIBLE_DEVICES=2 nohup \
  /home/guozhong/miniconda3/envs/USFM/bin/python -u \
  evaluate_heart_three_splits.py \
  --run-dir "$EVAL_RUN" \
  --output-dir "$EVAL_OUT" \
  --bootstrap-repeats 2000 \
  --workers 4 \
  --wandb-mode online \
  > "${EVAL_OUT}.log" 2>&1 < /dev/null &

echo $!

#5418.4的figure4补充实验
启动gou0
CUDA_VISIBLE_DEVICES=0 nohup \
  "$PYTHON" train_heart_sci_level_v18_4_ablation.py train \
  --suite "$SUITE" \
  --methods full no_hierarchy ce_control resnet50_baseline \
  --seeds 42 123 2026 \
  --device cuda \
  --resume \
  > /home/guozhong/mydirectory/USFM-master/logs/heart_v18_4_figure4_20260925_235249_gpu0.log \
  2>&1 < /dev/null &

echo "GPU0 PID=$!"

启动gpu2
CUDA_VISIBLE_DEVICES=2 nohup \
  "$PYTHON" train_heart_sci_level_v18_4_ablation.py train \
  --suite "$SUITE" \
  --methods no_cbam no_js convnext_baseline swin_t_baseline \
  --seeds 42 123 2026 \
  --device cuda \
  --resume \
  > /home/guozhong/mydirectory/USFM-master/logs/heart_v18_4_figure4_20260925_235249_gpu2.log \
  2>&1 < /dev/null &

echo "GPU2 PID=$!"

日志 tail -f /home/guozhong/mydirectory/USFM-master/logs/heart_v18_4_figure4_20260925_235249_gpu0.log
    tail -f /home/guozhong/mydirectory/USFM-master/logs/heart_v18_4_figure4_20260925_235249_gpu2.log