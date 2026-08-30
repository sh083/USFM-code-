#!/bin/bash

echo "=========================================="
echo "🎯 V10.2 温和版本训练"
echo "=========================================="
echo ""
echo "改进策略:"
echo "  更保守的调整，接近 V3 但略微优化："
echo "  - Benign 权重调整: 0.8x → 0.95x (轻微降低)"
echo "  - Malignant 权重调整: 1.2x → 1.10x (轻微提升)"
echo "  - Normal 权重: 保持 1.0x"
echo "  - Gamma: 2.5 (从 3.0 降低，减少过度关注难样本)"
echo ""
echo "预期改进:"
echo "  ✅ Benign recall: 28.8% → 50-60%"
echo "  ✅ Malignant recall: 保持 65-75%"
echo "  ✅ Normal recall: 95% → 70-80%"
echo "  ✅ 总准确率: 51.72% → 58-63%"
echo ""
echo "Alpha 权重对比:"
echo "  V3:    [0.316, 0.303, 0.381]"
echo "  V10:   [0.184, 0.398, 0.418]"
echo "  V10.2: [0.218, 0.364, 0.418]"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_2_MODERATE_${TIMESTAMP}.log"

echo "开始训练..."
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "预计训练时间: ~2小时（早停 patience=30）"
echo ""
echo "验证命令:"
echo "  tail -100 ${LOG_FILE} | grep -E 'alpha strategy|Alpha weights|Gamma:'"
echo "=========================================="
echo ""

# 运行训练
cd /home/guozhong/mydirectory/USFM-master
python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=v10_2_moderate \
    +train.focal_gamma=2.5 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

