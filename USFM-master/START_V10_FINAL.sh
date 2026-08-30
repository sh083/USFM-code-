#!/bin/bash

echo "=========================================="
echo "🎯 V10 Anti-Collapse 终极修复版"
echo "=========================================="
echo ""
echo "修复内容:"
echo "  1. ✅ 在 baseconfig.yaml 中添加了 Focal Loss 默认参数"
echo "  2. ✅ BUSI_finetune.yaml 中的 V10 参数将覆盖默认值"
echo "  3. ✅ alpha_strategy: anti_collapse"
echo "  4. ✅ focal_gamma: 3.0"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_BASECONFIG_FIXED_${TIMESTAMP}.log"

echo "开始训练..."
echo "  配置: experiment=task/BUSI_finetune"
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "训练开始，请等待约1分钟后检查日志"
echo "检查命令: grep -E 'alpha strategy|Alpha weights|Gamma:' ${LOG_FILE}"
echo "=========================================="
echo ""

# 运行训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

