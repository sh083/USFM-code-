#!/bin/bash

echo "=========================================="
echo "🎯 V10 全新开始训练（无 checkpoint 恢复）"
echo "=========================================="
echo ""
echo "关键修复:"
echo "  1. ✅ 已删除所有旧 checkpoints"
echo "  2. ✅ 将从头开始训练"
echo "  3. ✅ alpha_strategy: anti_collapse"
echo "  4. ✅ focal_gamma: 3.0"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_FRESH_START_${TIMESTAMP}.log"

echo "开始全新训练..."
echo "  配置: experiment=task/BUSI_finetune"
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "预计训练时间: ~2小时（200 epochs）"
echo "检查命令: tail -100 ${LOG_FILE} | grep -E 'alpha strategy|Alpha weights|Gamma:'"
echo "=========================================="
echo ""

# 运行训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

