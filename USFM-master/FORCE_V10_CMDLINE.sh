#!/bin/bash

echo "=========================================="
echo "🎯 强制启用 V10 配置（命令行覆盖）"
echo "=========================================="
echo ""
echo "策略:"
echo "  使用 Hydra 命令行参数直接覆盖配置"
echo "  绕过所有配置文件合并问题"
echo ""
echo "参数设置:"
echo "  ✅ +train.alpha_strategy=anti_collapse"
echo "  ✅ +train.focal_gamma=3.0"
echo "  ✅ +train.early_stop_patience=30"
echo "  ✅ +train.use_focal_loss=true"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_CMDLINE_${TIMESTAMP}.log"

echo "开始训练..."
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "预计训练时间: ~2小时（200 epochs, early_stop_patience=30）"
echo ""
echo "监控命令:"
echo "  tail -100 ${LOG_FILE} | grep -E 'alpha strategy|Alpha weights|Gamma:'"
echo "=========================================="
echo ""

# 运行训练 - 使用命令行参数强制覆盖（使用 + 前缀添加新字段）
python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=anti_collapse \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

