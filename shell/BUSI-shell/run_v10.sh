#!/bin/bash

# V10训练脚本 - 防止benign类主导
# 策略: 降低benign权重 + 提高gamma

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_v10_${TIMESTAMP}.log"

echo "======================================"
echo "🚀 Starting V10 Training (Anti-Collapse)"
echo "======================================"
echo ""
echo "Key Changes:"
echo "  - Alpha: [0.184, 0.398, 0.418] (降低benign，提升malignant)"
echo "  - Gamma: 3.0 (强力关注难例)"
echo "  - Strategy: anti_collapse"
echo ""
echo "Logging to: ${LOG_FILE}"
echo ""

# 清除旧checkpoint
echo "🧹 Cleaning old checkpoints..."
rm -rf outputs/2025-10-31/*/

# 运行训练
echo "🎯 Starting training..."
python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "======================================"
echo "✅ V10 Training Finished"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. Check log: grep 'Best validation' ${LOG_FILE}"
echo "  2. Analyze: ./analyze_v10.sh"
echo ""

