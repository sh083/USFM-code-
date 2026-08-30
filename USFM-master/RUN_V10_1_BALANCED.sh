#!/bin/bash

echo "=========================================="
echo "🎯 V10.1 平衡版本训练"
echo "=========================================="
echo ""
echo "改进策略:"
echo "  基于 V10 的问题（benign recall 28.8%），做出调整："
echo "  - Benign 权重调整: 0.8x → 0.9x (减少惩罚)"
echo "  - Malignant 权重调整: 1.2x → 1.15x (适度提升)"
echo "  - Normal 权重: 保持 1.0x"
echo "  - Gamma: 保持 3.0 (强难样本关注)"
echo ""
echo "预期改进:"
echo "  ✅ Benign recall: 28.8% → 40-50%"
echo "  ✅ Malignant recall: 保持 70-75%"
echo "  ✅ Normal recall: 95% → 80-90% (仍然很好)"
echo "  ✅ 总准确率: 51.72% → 55-60%"
echo ""
echo "Alpha 权重对比:"
echo "  V10:   [0.184, 0.398, 0.418]"
echo "  V10.1: [0.207, 0.380, 0.413]"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_BALANCED_${TIMESTAMP}.log"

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
    +train.alpha_strategy=v10_1_balanced \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

