# v18.4 Figure 4：基线、消融、多种子及患者配对比较

本包是可以独立运行的完整实验实现，直接读取患者文件夹中的图像，不依赖旧脚本的 `main()`，不覆盖旧代码、旧日志或旧模型。模型核心来自已经审查的 `train_heart_sci_level_v18_4_frame_generalization.py`，原文件 SHA256 为 `731c903c2f6974f553be38c187d2d5830078085f2bea5ea44def841e8d54d54f`。

**交付状态：代码和软件验证已完成；本机未训练真实数据，也未完成 W&B 在线上传。** 当前会话无法解析服务器 SSH 地址，且本地 USFM 环境没有 W&B SDK。服务器运行下面的命令后会上传源代码、训练曲线、汇总统计和 Figure 4。合成数据仅用于程序测试，不能作为论文结果。

## 1. 需要补哪些实验

建议至少 **8 组 × 3 个种子 = 24 次完整训练**；种子预先固定为 42、123、2026。预算充足时，可在初始化时直接固定 5 个种子，例如 42、123、2026、3407、5678，共 40 次；不能看完结果后挑选较好的 3 个。

| 实验名 | 骨干 | CBAM | 层级监督和融合 | JS 权重 | 主损失 | 作用 |
|---|---|---|---|---|---|---|
| full | ConvNeXt-B | 有 | 有 | 0.05 | Focal | 完整模型 |
| no_cbam | ConvNeXt-B | 无 | 有 | 0.05 | Focal | 检查注意力的增益 |
| no_hierarchy | ConvNeXt-B | 有 | 无 | 0 | Focal | 检查整个层级机制的增益 |
| no_js | ConvNeXt-B | 有 | 有 | 0 | Focal | 单独检查一致性约束 |
| ce_control | ConvNeXt-B | 有 | 有 | 0.05 | CE | 单独检查 focal 调制 |
| convnext_baseline | ConvNeXt-B | 无 | 无 | 0 | CE | 标准同骨干基线 |
| resnet50_baseline | ResNet-50 | 无 | 无 | 0 | CE | CNN 基线 |
| swin_t_baseline | Swin-T | 无 | 无 | 0 | CE | Transformer 基线 |

各骨干均使用 torchvision 的 ImageNet-1K V1 预训练权重。标准基线保留骨干的标准特征处理，以线性三分类头替代原 ImageNet 分类器；Full 和各消融保留原 384 维共享 MLP。它们使用统一的微调配方，不代表对每种骨干进行同等预算的独立超参数搜索后的最佳结果。不能宣称已经战胜“充分优化的所有架构”。

计算准备：需要可运行原 ConvNeXt-B/448 配置的 GPU；24 次训练总耗时应以首个 run 的实际耗时估算，本包没有虚构完成时间。保存 `last.pt`（含优化器与 EMA）和 `best.pt` 会需要数十 GB 磁盘空间，另预留临时原子写入空间。图像哈希审计也会读取整个数据集，开始训练前的一段静默不等于程序卡死。

**消融定义：**

- 去层级时，两个辅助头的参数停止训练，辅助监督、层级概率融合及依赖该分支的 JS 同时关闭。保留原共享 MLP 初始化和辅助头占位，主分类头照常训练。它是机制整体消融，不能将其解释成只去掉某一项损失。
- 去 JS 时，其他设置不变。JS 是病变患者子批次内两种 Simple/Complex 条件分布的一致性。
- CE 对照准确含义为 `gamma=0`，保留 `[1,1.05,1.05]` 类别权重和 0.05 标签平滑；检验的是 focal 因子，不是同时删除权重和平滑。其公式为逐样本平滑 CE × 真实类别权重后求样本均值，避免 PyTorch 默认加权 CE 的分母差异。
- ConvNeXt 标准基线与 Full 同时有多项差异，不能只用这对模型归因于 CBAM。
- 配对的是同一划分、同一患者、同一 seed 编号；不同架构的随机数消耗不同，不能声称每个训练随机事件完全一致。

## 2. 安装及最短运行方式

把整个 `heart_v18_4_figure4_suite` 文件夹放到服务器项目目录内；模块文件必须保留在同一目录。建议使用原有 USFM 环境，先检查版本，不要为了本包重装 CUDA/PyTorch：

```bash
cd /home/guozhong/mydirectory/USFM-master/heart_v18_4_figure4_suite
conda activate USFM
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -m pip install 'wandb>=0.19,<0.27' 'matplotlib>=3.8,<3.11' 'scikit-learn>=1.4,<1.7'
wandb login
python -m unittest -v test_suite
```

服务器上建议使用日期启动器。它会为 suite、控制台日志及 W&B group 使用同一个 `YYYYMMDD_HHMMSS` 标识：

```bash
bash run_figure4_dated.sh train
# 确认全部开发结果后执行完整冻结和内部测试时：
# bash run_figure4_dated.sh all 20260925_235249
```

第二条必须填写第一次训练所用的原始时间标识，才能继续同一个 suite；不要用新的时间标识创建重复实验。日志默认保存到 `/home/guozhong/mydirectory/USFM-master/logs/heart_v18_4_figure4_YYYYMMDD_HHMMSS.log`。

`wandb login` 已完成时无需重复；不要把 API key 写进源码或发送到聊天。默认沿用此前日志的 W&B entity `sh2002083-zhengzhou-university`、project `fetal-echo-3class`，group `v18.4-figure4`。

先训练全部 24 组，结束后自动生成**验证集开发图**：

```bash
bash run_figure4.sh \
  /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
  /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds \
  train
```

若事先已决定所有配置并希望训练、冻结、内部测试、论文图全自动顺序运行，把最后一个参数改为 `all`：

```bash
bash run_figure4.sh \
  /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
  /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds \
  all
```

第二条命令也能在第一条训练完成后执行。已有完成记录会读取缓存；不会重复训练，也不会按测试结果重新选模型。首次运行将下载缺失的 torchvision 预训练权重；无网络的服务器须预先把相应权重放入标准 Torch cache。

目录结构必须是 `train|val|test / normal717|simple718|complex702 / 患者ID / 图像`。旧目录名称中的 717/718/702 不是现在的真实人数；程序将重新统计并记录真实患者/帧数量。

## 3. 可分步执行的入口

以下命令都在代码包目录执行；输出目录应指向同一 suite。

```bash
python train_heart_sci_level_v18_4_ablation.py init \
  --data-dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
  --suite /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds \
  --seeds 42 123 2026 --wandb-mode online

python train_heart_sci_level_v18_4_ablation.py publish-code \
  --output-dir /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds/code_upload

python train_heart_sci_level_v18_4_ablation.py train \
  --suite /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds --resume

python train_heart_sci_level_v18_4_ablation.py finalize \
  --suite /home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_figure4_3seeds
```

`finalize` 要求全部预先登记的训练已完成；先冻结所有 best checkpoint 和验证集选定的融合权重，再评估同一内部测试集，最后生成并上传图。需要手动拆分时使用 `freeze` 和 `evaluate-test`。

只重绘已有结果，无需 GPU、不重新推理：

```bash
python train_heart_sci_level_v18_4_ablation.py figure --suite /绝对路径/suite --split test
python train_heart_sci_level_v18_4_ablation.py status --suite /绝对路径/suite
```

`--split val` 输出明确带“用于模型选择”的开发图；不能把该图写成独立测试结果。路径 `/绝对路径/suite` 是待替换占位符。

训练被中断后，用相同命令加 `--resume`。程序恢复模型、EMA、优化器、scheduler、GradScaler、随机状态、epoch 和早停状态；不完整的原子写入不会替换完成文件。CPU 回归测试验证了按 epoch 恢复与不中断训练的模型参数完全一致；不承诺跨 GPU/软件版本逐位相同。

可通过 `train --methods full no_cbam --seeds 42 123 2026` 分批运行预登记矩阵中的任务，其余方法随后补齐。首次 `init` 支持 `--workers`、`--batch-size`、`--grad-accum`、`--eval-batch-size`、`--epochs`、`--patience` 等。初始化后不允许直接改配置；改动必须使用新的 suite，不可与已有结果混合。默认单 GPU 顺序训练，避免未知显存下自动并行任务。

## 4. 自动生成的 Figure 4 和统计文件

输出目录是 `<suite>/figures/test/`（开发图在 `figures/validation/`）：

- `figure4.pdf`：矢量论文图；`figure4.svg`：可编辑图；`figure4.png`：300 dpi 图。
- `metrics.csv`：24 行患者级结果，保留全部种子。
- `summary.csv`：每方法跨种子均值、样本标准差，包括 accuracy、macro-F1、macro-AUC、各类 recall、ECE、Brier。
- `paired_seed_differences.csv`：Full 对每个对照的逐种子配对差值，共 21 行。
- `paired_differences.csv`：7 个预指定对比的平均差值及置信区间。
- `analysis.json`：输入预测文件哈希、患者数量、种子、bootstrap 定义及限制。
- `caption.txt`：英文图注草稿，需按最终研究设计确认。

四个面板分别为 A 骨干基线、B 模块消融、C 各类召回率、D Full 减对照的 macro-F1 配对差值。图上 F1/recall 用百分数；D 用百分点。CSV 的原始比例在 0–1 范围，差值例如 `0.02` 等于 2 个百分点。

**统计对象是患者，不是图像帧。** 每个患者的全部帧先做概率算术平均。A/B 展示 3 次独立训练的均值 ± 样本 SD，不能叫 95% CI。D 每次按真实类别分层重采样患者，所有方法、所有匹配种子共用同一重采样患者集合，先算每个种子的 F1 差，再对种子求均值，共 5000 次。

D 的深色区间是逐比较 percentile 95% CI；浅色区间为全部 7 个对比的 Bonferroni 校正 percentile 区间，以近似控制家族覆盖率。bootstrap 覆盖率是近似的，尤其尾部分位数存在 Monte Carlo 波动；希望更稳定可在初始化时设置 `--bootstrap-repeats 20000`。不自动添加显著性星号、不把种子当作额外患者、不把三个 seed 预测平均成 ensemble 后冒充多种子比较。

这些 CI **条件于已训练的这几个种子及当前类别人数**，不充分反映未来重新训练或新中心抽样的全部不确定性。3 seeds 是实用的起点，不是高把握度的种子总体推断。临床意义应结合差值大小及区间解释；消融退化小或跨零也应如实报告。

## 5. W&B 内容、断网与补上传

W&B 显示各训练 run 的 epoch 曲线、验证指标、最优 epoch/融合权重；冻结测试另建 run；出图 run 记录图像和 Table，并提供 PDF/PNG/SVG/CSV artifact。`publish-code` 上传完整源文件作为 code artifact。患者影像、患者 ID、逐患者 `.npz`、数据 manifest、模型权重不上传。

只有 `code_upload_receipt.json` 中 `uploaded=true` 或相应 `wandb_status.json` 中 `upload_completed=true` 才说明该次在线提交完成。登录、权限、网络失败会写 `wandb_upload_failure.json`；本地训练不因此丢失结果。此类失败不能表述成已上传。

若服务器长期断网，**初始化时**选择 `--wandb-mode offline`，SDK 将保存在本地；恢复网络后可按 [W&B 官方离线同步说明](https://docs.wandb.ai/support/models/articles/how-do-i-deal-with-network-issues) 逐个执行 `wandb sync <offline-run目录>`。离线模式不支持在线式连续 resume 语义，可能有多个离线 session；本地 `history.csv` 和封存结果是最终依据。

如果在线初始化失败，或需要从完整本地结果重新上传，可以执行：

```bash
python train_heart_sci_level_v18_4_ablation.py sync-results \
  --suite /绝对路径/suite --wandb-mode online
```

它会核验本地结果并以 recovered run 上传汇总，不训练、不重新选权重、不读取原始影像做推理。若使用不同账号，可在 `publish-code`、`sync-results` 中传入 `--wandb-entity` 和 `--wandb-project`，不修改已经冻结的研究协议。

## 6. 相对旧 v18.4 的修改与保留

保留：ConvNeXt-B、stage 3/4 CBAM、共享 MLP 和三头、原 focal/层级/JS 损失定义、每患者每 epoch 8 帧、448 letterbox、增强、AdamW、warmup/cosine、参数 EMA、验证选择分数和融合候选集。EMA 仍只平均参数，BatchNorm buffers 沿用训练状态；历史 JS 仍以当前微批次病变患者数求均值。故 `batch=2, grad_accum=4` 不能被写成数学上等价于单批次 8 张；不要随意更换后跨方法混用。

修复和新增：

1. 逐图像 SHA256、患者身份、标签、划分和文件清单冻结；相同人数下替换图片/移动标签也会被拒绝。
2. 识别已知 `NS/NC/SN/SC/CN/CS + 数字 + __` 标签复核前缀。若不同患者碰巧重名，需提供经过核验的完整 identity-map，不能盲目给 ID 加 split 前缀来消除泄漏报警。自动哈希仅识别字节完全重复，不能证明不存在转码、裁剪或近重复影像。
3. 全部模型和融合权重完成后统一冻结，任何测试评估前禁止继续训练或重新选择。测试中断可在同一封存模型/数据下恢复；完成后只返回有哈希核验的缓存。
4. 概率统一 FP32 计算；梯度累积尾部按实际微批次数归一；AMP 溢出跳步时不更新 EMA；保存软硬件版本和参数量。
5. 种子数自动从真实注册矩阵读取，避免单种子被命名成 three-seed ensemble。
6. 缺失任何预登记实验时不生成完整论文图；测试阶段不能启用截断批次调试路径。

新封装、FP32 概率处理、随机初始化的消费次序等可能导致新 Full/seed42 不逐位复现历史分数。因此 **本图全部 24 次使用同一新版实现重跑**，旧 seed42 结果可单列为既往开发记录，不能偷偷混入新版矩阵。自动化不保证指标上升。

## 7. 论文解释边界与完成标准

当前“Simple”含研究定义的轻度心脏/血管发现，程序不擅自修改病种标签。所有评价以产前专家诊断为参考，不能写成已经产后超声、手术或病理确诊。相关分类定义及病例流程仍须由作者确认。

这个内部测试集已经在以前 v18.4 开发中被查看过。此次技术冻结能阻止新的测试驱动调参，但不能让历史上已查看的测试集重新成为“从未接触的最终测试集”。论文应披露此前开发过程；另外两家医院的数据仍是重要的独立验证证据。

本包专门完成 Figure 4 的内部比较，**没有把外部医院数据混入任何训练、调参或 bootstrap**；外部验证和医师对照/解释性图不是本包的输出。外部集尚在收集，可后续在固定模型和分析方案下单独评估。

Figure 4 完成的实际标志：24 个训练完成、同一患者矩阵的测试缓存齐全、图表与 CSV 一致、各方法全部种子均报告、数据差异和标签定义已解释、W&B 有实际上传回执。算法没有显著增益时，图也应保留真实结果。不能由一张消融图保证期刊分区或影响因子。

## 8. 文件索引

`train_heart_sci_level_v18_4_ablation.py` 命令入口；`model_core.py` 原研究核心；`models.py` 模型及变换；`engine.py` 训练/测试；`protocol.py` 数据与实验冻结；`figure4.py` 配对统计/绘图；`wandb_support.py` 日志上传；`test_suite.py` 软件回归测试；`run_figure4.sh` 一键流程；`experiment_matrix.csv` 实验矩阵。

运行正式数据前应先完成本包软件测试。测试包含合成图像上的训练链路与真实骨干 CPU 前向；未在本次环境验证 CUDA 全规模训练、真实数据扫描、W&B 在线集成。缺失这些验证不会被表述成已经完成。
