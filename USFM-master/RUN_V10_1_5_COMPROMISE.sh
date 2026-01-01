#!/bin/bash

##########################################
# V10.1.5 Compromise Training Script
# 折中版本 - 在V10.1和V10.2之间取得平衡
##########################################

echo "=========================================="
echo "🎯 V10.1.5 COMPROMISE Training"
echo "=========================================="
echo ""
echo "策略说明:"
echo "  - Alpha权重: [0.195, 0.390, 0.415]"
echo "  - Benign权重: 0.85x (比V10.1的0.90更激进)"
echo "  - Malignant权重: 1.18x (比V10.1的1.15略强)"
echo "  - Normal权重: 1.00x (保持不变)"
echo "  - Gamma: 3.0 (保持强关注困难样本)"
echo ""
echo "目标:"
echo "  ✓ Benign召回率: 35-38%"
echo "  ✓ Malignant召回率: 80-85% (医疗安全优先)"
echo "  ✓ Normal召回率: 92-95%"
echo "  ✓ 总体准确率: 55-58%"
echo ""
echo "=========================================="

# 生成日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_5_COMPROMISE_${TIMESTAMP}.log"

echo "开始训练..."
echo "  日志文件: ${LOG_FILE}"
echo ""

# 运行训练
python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=v10_1_5_compromise \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo ""
echo "查看结果:"
echo "  tail -100 ${LOG_FILE} | grep -E 'Best|accuracy|Confusion'"
echo ""
echo "快速分析:"
echo "  grep -A 10 'Best validation accuracy' ${LOG_FILE}"
echo ""

