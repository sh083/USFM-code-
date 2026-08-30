#!/bin/bash
# 🎯 V10.1.8 BALANCED Training Script
# 目标: 在V10.1和V10.1.7之间取得平衡，改善Normal召回率同时保持Benign性能

echo "=========================================="
echo "🎯 V10.1.8 BALANCED Training"
echo "=========================================="
echo "策略分析:"
echo "  V10.1 原始:  Benign 69.3%, Malignant 71.2%, Normal 30.8%"
echo "  V10.1.7过激: Benign 23.9%, Malignant 65.2%, Normal 84.6%"
echo ""
echo "V10.1.8 Alpha权重:"
echo "  - Benign:    0.85x → 0.191 (温和降低)"
echo "  - Malignant: 1.05x → 0.340 (保持稳定)"
echo "  - Normal:    1.15x → 0.469 (温和提升)"
echo ""
echo "目标性能:"
echo "  - Benign 召回率:    50%+"
echo "  - Malignant 召回率: 65%+"
echo "  - Normal 召回率:    60%+"
echo "  - 总体准确率:       55%+"
echo "=========================================="
echo ""

# 创建日志文件
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_8_BALANCED_${TIMESTAMP}.log"

echo "⏳ Starting training..."
echo "   Log file: ${LOG_FILE}"
echo ""

# 执行训练
python main.py \
    experiment=task/BUSI_finetune \
    2>&1 | tee ${LOG_FILE}

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ] || grep -q "Best validation accuracy" ${LOG_FILE}; then
    echo "✅ Training Completed (or early stopped)"
    echo ""
    echo "📊 Results:"
    grep "Best validation accuracy" ${LOG_FILE} | tail -1
    echo ""
    echo "查看完整结果:"
    echo "  grep '🎯 Validation accuracy improved' ${LOG_FILE}"
    echo "  grep 'Confusion matrix' ${LOG_FILE} | tail -20"
else
    echo "❌ Training failed (Exit code: $EXIT_CODE)"
    echo ""
    echo "查看错误:"
    echo "  tail -50 ${LOG_FILE}"
fi
echo "=========================================="

