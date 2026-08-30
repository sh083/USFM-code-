#!/bin/bash
# V10.2.3 训练脚本 - Focal Gamma 4.5（平衡优化）

echo "=========================================="
echo "🎯 V10.2.3: Focal Gamma 4.5 平衡优化"
echo "=========================================="
echo ""
echo "📋 配置信息："
echo "  • Focal Gamma: 4.5 (从5.0降低)"
echo "  • Alpha Strategy: v10_2_1_malignant_focus"
echo "  • Alpha Weights: [0.25, 0.45, 0.30]"
echo ""
echo "🎯 优化目标："
echo "  • 保持Malignant召回率 > 80%"
echo "  • 提升Benign召回率 > 75%"
echo "  • 维持Normal召回率 > 90%"
echo "  • 降低Malignant假阴性（目标<8个）"
echo ""
echo "⏰ 开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 生成日志文件名
LOG_FILE="training_V10_2_3_FOCAL_GAMMA4_5_$(date +%Y%m%d_%H%M%S).log"

# 启动训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee "$LOG_FILE"

echo ""
echo "✅ 训练完成！"
echo "📄 日志文件: $LOG_FILE"
echo "⏰ 结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "📊 查看结果对比："
echo "   python compare_v10_versions.py"

