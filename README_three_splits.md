# V18.4：训练与三分区评估

训练代码：原来的 train_heart_sci_level_v18_4_frame_generalization.py，保持原样。
新增入口：evaluate_heart_three_splits.py，通过运行目录中的 training_source_snapshot.py 复用原模型及指标实现。

只在 train 上训练。val 用于开发和模型选择。冻结后对 test 推理，不计算梯度、不调参数。
不需要为了补全三个分区的指标重新训练已完成的 seed 42。

## 目前可以执行：固定 seed 42 的训练集和验证集评估

先确认选择的 GPU 空闲。以下以物理 GPU 2 为例；本批训练使用 GPU 0。

```bash
cd /home/guozhong/mydirectory/USFM-master
EVAL_RUN=/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_frame448_focal_seed42_retrain_20260912_223420
EVAL_OUT="$EVAL_RUN/eval_train_val_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=2 /home/guozhong/miniconda3/envs/USFM/bin/python evaluate_heart_three_splits.py \
  --run-dir "$EVAL_RUN" --output-dir "$EVAL_OUT" \
  --bootstrap-repeats 2000 --workers 4 --wandb-mode online
```

训练集使用全部图像、无随机增强、同一验证选定 checkpoint 和融合权重。
这些训练集指标是拟合表现，验证集指标仍受模型选择影响；其 CI 不会消除选择偏差。

## 方案冻结后：三分区完整报告

所有要比较的模型、种子、融合权重、主要终点及统计方法确定后，再执行。
不要因为验证集表现好就提前声明协议已冻结。

```bash
cd /home/guozhong/mydirectory/USFM-master
EVAL_RUN=/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_frame448_focal_seed42_retrain_20260912_223420
EVAL_OUT="$EVAL_RUN/eval_all_splits_$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES=2 /home/guozhong/miniconda3/envs/USFM/bin/python evaluate_heart_three_splits.py \
  --run-dir "$EVAL_RUN" --output-dir "$EVAL_OUT" \
  --include-test --protocol-frozen \
  --bootstrap-repeats 5000 --workers 4 --wandb-mode online
```

该入口调用原训练快照的 --eval_only --evaluate_test --final_test_once，保留原测试锁。
如果原测试已完成，复用已保存预测。若锁显示 started 而未完成，则停止并要求检查失败原因，不删除锁。
评估输出目录必须不存在，避免覆盖。

## 输出

- protocol.json：来源、checkpoint 哈希、融合权重和评估用途。
- report.json：每种子、每分区的患者级和帧级指标，患者 bootstrap 95% CI，患者级种子汇总。
- metrics.csv：可用于论文表格的汇总数值。
- *_patient_predictions_seed_*.npz：患者 ID、标签及概率，仅保存在服务器。
- W&B：汇总指标、报告与代码，不主动上传患者预测文件或影像。

每个 run-dir 只报告 config.json 中已有的种子，不合并其他目录的模型。
旧 seed 42 与 F_full_extra_seeds 的 123/2026 分别评估，跨目录汇总另行完成。
单种子 SD=0 是原汇总函数的约定，不能作为稳定性证据；按三个实际种子报告。
原训练脚本的 three_seed_ensemble 命名是固定字段；实际种子数应以配置为准。

## 验证范围

交付时验证命令行保护、Python 语法及合成数据的原始推理/指标/bootstrap接口。
未开启真实测试集，未执行全部图像的端到端评估。首次运行将检查验证结果复现。
分区计数与 ID 重叠审计不能证明每个图像内容和历史身份映射完全未变，需保持原数据不可变。
