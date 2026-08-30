#!/bin/bash
# 测试集评估脚本 - V10.2.3

echo "=========================================="
echo "🧪 V10.2.3 测试集评估"
echo "=========================================="
echo ""
echo "📋 评估信息："
echo "  • 模型：V10.2.3 (focal_gamma=4.5)"
echo "  • 测试集：242个样本"
echo "  • 验证集性能：89.41%"
echo ""
echo "⏰ 开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 生成日志文件名
LOG_FILE="test_V10_2_3_$(date +%Y%m%d_%H%M%S).log"

# 运行测试集评估
python main.py experiment=task/BUSI_finetune \
    mode=test \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "✅ 测试完成！"
echo "📄 日志文件: $LOG_FILE"
echo "⏰ 结束时间: $(date '+%Y-%m-%d %H:%M:%S')"

