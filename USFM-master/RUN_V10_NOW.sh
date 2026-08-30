#!/bin/bash

echo "======================================"
echo "🚀 V10 Anti-Collapse Training"
echo "======================================"
echo ""
echo "清理缓存..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
echo "✅ 缓存已清理"
echo ""

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_v10_anti_collapse_${TIMESTAMP}.log"

echo "开始训练..."
echo "  配置: experiment=task/BUSI_finetune"
echo "  Alpha策略: anti_collapse"
echo "  Gamma: 3.0"
echo "  日志文件: ${LOG_FILE}"
echo ""

python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "======================================"
echo "✅ 训练完成！"
echo "======================================"
echo ""
echo "查看关键信息:"
echo "  grep 'alpha strategy' ${LOG_FILE}"
echo "  grep 'Alpha weights' ${LOG_FILE}"
echo "  grep 'Gamma' ${LOG_FILE}"
echo "  grep 'Best validation' ${LOG_FILE}"
echo ""

