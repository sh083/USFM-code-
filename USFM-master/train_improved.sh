#!/bin/bash

# 改进版BUSI分类训练脚本
# 使用Focal Loss + WeightedRandomSampler + 早停机制

echo "=========================================="
echo "开始改进版BUSI训练"
echo "=========================================="
echo ""
echo "改进措施："
echo "1. ✅ Focal Loss (gamma=2.0) - 关注难分类样本"
echo "2. ✅ WeightedRandomSampler - 平衡类别采样"
echo "3. ✅ 早停机制 (patience=20) - 防止模型退化"
echo "4. ✅ 提高学习率 (5e-6 -> 1e-4) - 帮助跳出局部最优"
echo "5. ✅ 增加warmup (5 epochs) - 稳定训练"
echo ""
echo "=========================================="

# 设置日志文件名（带时间戳）
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_improved_${TIMESTAMP}.log"

# 运行训练并保存日志
python main.py experiment=task/BUSI_finetune_improved 2>&1 | tee "$LOG_FILE"

echo ""
echo "=========================================="
echo "训练完成！"
echo "日志已保存到: $LOG_FILE"
echo "=========================================="

