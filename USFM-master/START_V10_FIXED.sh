#!/bin/bash

echo "=========================================="
echo "🎯 V10 训练启动（已修复所有问题）"
echo "=========================================="
echo ""
echo "修复内容:"
echo "  1. ✅ 修复了 cls_trainer.py 的缩进问题"
echo "  2. ✅ 使用不带 + 的参数覆盖语法"
echo "  3. ✅ 确保 V10 参数正确应用"
echo ""
echo "V10 配置:"
echo "  • alpha_strategy: anti_collapse"
echo "  • focal_gamma: 3.0"
echo "  • early_stop_patience: 30"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_FIXED_${TIMESTAMP}.log"

echo "开始训练..."
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "预计训练时间: ~2小时（200 epochs）"
echo ""
echo "1分钟后检查配置:"
echo "  tail -100 ${LOG_FILE} | grep -E 'alpha strategy|Alpha weights|Gamma:'"
echo ""
echo "监控训练进度:"
echo "  watch -n 60 \"tail -30 ${LOG_FILE} | grep 'Val Acc\\|improved to'\""
echo "=========================================="
echo ""

# 🎯 关键: 不使用 + 因为这些参数在配置文件中已存在
# Hydra 会直接覆盖这些值
python main.py \
    experiment=task/BUSI_finetune \
    train.alpha_strategy=anti_collapse \
    train.focal_gamma=3.0 \
    train.early_stop_patience=30 \
    2>&1 | tee "${LOG_FILE}"

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ 训练完成"
    echo ""
    echo "查看最佳结果:"
    echo "  grep 'Max accuracy' ${LOG_FILE}"
    echo ""
    echo "查看 V10 配置确认:"
    echo "  grep -E 'alpha strategy|Alpha weights|Gamma:' ${LOG_FILE} | head -5"
else
    echo "❌ 训练失败 (退出码: $EXIT_CODE)"
    echo ""
    echo "查看错误信息:"
    echo "  tail -50 ${LOG_FILE}"
fi
echo "=========================================="

