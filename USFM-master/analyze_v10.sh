#!/bin/bash

# 查找最新的 training_v10_*.log 文件
LATEST_LOG=$(ls -t training_v10_*.log 2>/dev/null | head -n 1)

if [ -z "$LATEST_LOG" ]; then
    echo "❌ No V10 training log found."
    exit 1
fi

echo "======================================"
echo "📊 V10 Training Analysis"
echo "======================================"
echo ""
echo "Log file: ${LATEST_LOG}"
echo ""

# 提取关键信息
echo "🎯 Key Metrics:"
echo "----------------------------------------"

BEST_ACC=$(grep "Best validation accuracy:" "${LATEST_LOG}" | tail -n 1 | awk '{print $4}')
BEST_EPOCH=$(grep "Best validation accuracy:" "${LATEST_LOG}" | tail -n 1 | sed -n 's/.*at epoch \([0-9]*\).*/\1/p')
ALPHA=$(grep "Alpha weights:" "${LATEST_LOG}" | tail -n 1 | awk -F': ' '{print $2}')

if [ -n "$BEST_ACC" ]; then
    echo "  Best Accuracy: ${BEST_ACC}"
    echo "  Best Epoch: ${BEST_EPOCH}"
else
    BEST_ACC=$(grep "Max accuracy:" "${LATEST_LOG}" | tail -n 1 | awk '{print $3}')
    echo "  Max Accuracy: ${BEST_ACC}"
fi

echo "  Alpha Weights: ${ALPHA}"
echo ""

# 提取最佳epoch的confusion matrix
echo "🔍 Best Epoch Confusion Matrix:"
echo "----------------------------------------"

if [ -n "$BEST_EPOCH" ]; then
    # 查找best epoch附近的confusion matrix
    grep -A 20 "Epoch ${BEST_EPOCH}]" "${LATEST_LOG}" | grep -A 3 "Confusion matrix:" | tail -n 3
else
    # 查找最后一次Max accuracy之后的confusion matrix
    tac "${LATEST_LOG}" | grep -B 10 "Max accuracy:" | grep -B 3 "Confusion matrix:" | head -n 3 | tac
fi

echo ""

# 计算召回率
echo "📈 Recall Analysis:"
echo "----------------------------------------"
echo "From confusion matrix above:"
echo "  benign recall    = benign[0,0] / (benign[0,0] + benign[0,1] + benign[0,2])"
echo "  malignant recall = malignant[1,1] / (malignant[1,0] + malignant[1,1] + malignant[1,2])"
echo "  normal recall    = normal[2,2] / (normal[2,0] + normal[2,1] + normal[2,2])"
echo ""

# 检查是否有benign主导问题
echo "⚠️  Checking for benign dominance..."
echo "----------------------------------------"

# 提取预测分布
PRED_DIST=$(grep "Predicted labels distribution:" "${LATEST_LOG}" | tail -n 1)
echo "${PRED_DIST}"

# 检查benign预测比例
BENIGN_PRED=$(echo "${PRED_DIST}" | grep -oP "np\.int64\(0\): np\.int64\(\K[0-9]+" || echo "0")
TOTAL_SAMPLES=117

if [ "$BENIGN_PRED" -gt 90 ]; then
    echo ""
    echo "❌ WARNING: Benign class still dominates (${BENIGN_PRED}/117 predictions)"
    echo "   Suggestion: Further reduce benign alpha or increase gamma"
elif [ "$BENIGN_PRED" -lt 30 ]; then
    echo ""
    echo "⚠️  WARNING: Benign class underrepresented (${BENIGN_PRED}/117 predictions)"
    echo "   Suggestion: Slightly increase benign alpha"
else
    echo ""
    echo "✅ Good: Balanced prediction distribution (benign: ${BENIGN_PRED}/117)"
fi

echo ""
echo "======================================"
echo "📝 Comparison with Previous Versions"
echo "======================================"
echo ""
echo "V8  (Epoch 13): 55.6% acc, malignant recall 23%, benign recall 77%"
echo "V9  (Planned):  Enhanced augmentation + gamma 2.5"
echo "Current (Epoch 7): 57.3% acc, malignant recall 6.5%, benign recall 95%"
echo "V10 (Anti-collapse): Alpha [0.18, 0.40, 0.42], gamma 3.0"
echo ""

echo "======================================"
echo "🎯 Next Steps"
echo "======================================"
echo ""
echo "If malignant recall improved to 25-35%:"
echo "  ✅ Success! V10 solved the collapse problem"
echo ""
echo "If benign still dominates (>80 predictions):"
echo "  → Try V11: alpha [0.15, 0.45, 0.40], gamma 3.5"
echo ""
echo "If accuracy drops below 45%:"
echo "  → Revert to V8 and try different approach"
echo ""

