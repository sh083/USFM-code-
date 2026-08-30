#!/bin/bash

# V9结果分析脚本

if [ -z "$1" ]; then
    echo "用法: ./analyze_results.sh <训练日志文件>"
    echo "示例: ./analyze_results.sh training_v9_20251031_220000.log"
    exit 1
fi

LOG_FILE="$1"

if [ ! -f "${LOG_FILE}" ]; then
    echo "❌ 错误: 日志文件不存在: ${LOG_FILE}"
    exit 1
fi

echo "========================================="
echo "📊 V9训练结果分析"
echo "========================================="
echo ""
echo "日志文件: ${LOG_FILE}"
echo ""

# 提取Alpha权重
echo "🔍 Alpha权重:"
grep "Alpha weights:" "${LOG_FILE}" | head -1
echo ""

# 提取最佳准确率
echo "🎯 最佳验证准确率:"
grep "Best validation accuracy:" "${LOG_FILE}" | tail -1
echo ""

# 查找最佳epoch
BEST_EPOCH=$(grep "Best validation accuracy:" "${LOG_FILE}" | tail -1 | grep -oP 'epoch \K[0-9]+' || echo "未找到")

if [ "${BEST_EPOCH}" != "未找到" ]; then
    echo "📈 最佳Epoch: ${BEST_EPOCH}"
    echo ""
    echo "🔍 Epoch ${BEST_EPOCH} 详细信息:"
    echo "----------------------------------------"
    
    # 提取该epoch的混淆矩阵
    grep -A 25 "Train: \[${BEST_EPOCH}/" "${LOG_FILE}" | grep -A 10 "DEBUG: Confusion matrix:" | tail -5
    
    echo ""
    echo "📊 召回率分析:"
    
    # 提取混淆矩阵数字
    CONFUSION=$(grep -A 25 "Train: \[${BEST_EPOCH}/" "${LOG_FILE}" | grep -A 10 "DEBUG: Confusion matrix:" | tail -3)
    
    # 解析benign (第1行)
    BENIGN_LINE=$(echo "$CONFUSION" | sed -n '1p')
    BENIGN_CORRECT=$(echo "$BENIGN_LINE" | grep -oP '\[\[\s*\K[0-9]+' || echo "0")
    BENIGN_TOTAL=66
    BENIGN_RECALL=$(echo "scale=2; $BENIGN_CORRECT * 100 / $BENIGN_TOTAL" | bc)
    
    # 解析malignant (第2行)
    MAL_LINE=$(echo "$CONFUSION" | sed -n '2p')
    MAL_CORRECT=$(echo "$MAL_LINE" | awk '{print $3}')
    MAL_TOTAL=31
    MAL_RECALL=$(echo "scale=2; $MAL_CORRECT * 100 / $MAL_TOTAL" | bc)
    
    # 解析normal (第3行)
    NORMAL_LINE=$(echo "$CONFUSION" | sed -n '3p')
    NORMAL_CORRECT=$(echo "$NORMAL_LINE" | awk '{print $4}' | tr -d ']')
    NORMAL_TOTAL=20
    NORMAL_RECALL=$(echo "scale=2; $NORMAL_CORRECT * 100 / $NORMAL_TOTAL" | bc)
    
    echo "  benign (良性):    ${BENIGN_CORRECT}/${BENIGN_TOTAL} = ${BENIGN_RECALL}%"
    echo "  malignant (恶性): ${MAL_CORRECT}/${MAL_TOTAL} = ${MAL_RECALL}%"
    echo "  normal (正常):    ${NORMAL_CORRECT}/${NORMAL_TOTAL} = ${NORMAL_RECALL}%"
    echo ""
    
    # 对比V8
    echo "📊 对比V8 (Epoch 13):"
    echo "----------------------------------------"
    echo "                  V8      V9      变化"
    echo "总准确率:        55.6%   检测中   -"
    echo "benign召回率:    77%     ${BENIGN_RECALL}%   $(echo "$BENIGN_RECALL - 77" | bc)%"
    echo "malignant召回率: 23%     ${MAL_RECALL}%   $(echo "$MAL_RECALL - 23" | bc)%"
    echo "normal召回率:    35%     ${NORMAL_RECALL}%   $(echo "$NORMAL_RECALL - 35" | bc)%"
    echo ""
    
    # 评估结果
    echo "✅ 评估结果:"
    echo "----------------------------------------"
    
    MAL_RECALL_INT=$(echo "$MAL_RECALL" | cut -d. -f1)
    
    if [ "$MAL_RECALL_INT" -ge 35 ]; then
        echo "🎉 优秀！malignant召回率≥35%"
        echo "   建议: V9已达到目标，无需进一步调整"
    elif [ "$MAL_RECALL_INT" -ge 30 ]; then
        echo "✅ 良好！malignant召回率≥30%"
        echo "   建议: 可以接受，或尝试阈值调整进一步提升"
    elif [ "$MAL_RECALL_INT" -ge 25 ]; then
        echo "⚠️  及格，但仍有改进空间"
        echo "   建议: 尝试阈值调整或gamma=3.0 (V10)"
    else
        echo "❌ 未达标，malignant召回率<25%"
        echo "   建议: 立即尝试V10 (gamma=3.0)"
    fi
    echo ""
fi

# 检查早停
echo "🛑 早停信息:"
grep "Early stopping triggered" "${LOG_FILE}" || echo "   训练未触发早停"
echo ""

echo "========================================="
echo "📝 详细分析完成"
echo "========================================="
echo ""
echo "查看完整日志: cat ${LOG_FILE}"
echo ""

