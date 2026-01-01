#!/bin/bash

# 快速分析渐进式训练结果

echo "========================================="
echo "📊 渐进式训练结果分析"
echo "========================================="
echo ""

# 查找最新的三个阶段日志
LOGS=($(ls -t training_phase*.log 2>/dev/null | head -n 3))

if [ ${#LOGS[@]} -eq 0 ]; then
    echo "❌ 未找到任何训练日志！"
    echo "   请先运行 ./run_progressive_training.sh"
    exit 1
fi

echo "找到 ${#LOGS[@]} 个训练日志"
echo ""

for LOG in "${LOGS[@]}"; do
    PHASE_NUM=$(echo "$LOG" | grep -oP 'phase\K[0-9]')
    
    echo "========================================="
    echo "📍 阶段${PHASE_NUM}分析: ${LOG}"
    echo "========================================="
    
    # 提取最佳准确率
    BEST_ACC=$(grep "Best validation accuracy:" "$LOG" | tail -n 1 | awk '{print $4}')
    
    if [ -z "$BEST_ACC" ]; then
        BEST_ACC=$(grep "Max accuracy:" "$LOG" | tail -n 1 | awk '{print $3}')
    fi
    
    echo "✅ 最佳验证准确率: ${BEST_ACC}"
    
    # 提取最后一次混淆矩阵（通常是最佳epoch）
    echo ""
    echo "🎯 混淆矩阵（最佳epoch）:"
    
    # 查找最后一次 "Confusion matrix:" 之后的3行
    CONF_START=$(grep -n "time.*loss.*acc.*mem" "$LOG" | tail -n 1 | cut -d: -f1)
    
    if [ ! -z "$CONF_START" ]; then
        # 往回找最近的混淆矩阵
        CONF_LINE=$(grep -n "Confusion matrix:" "$LOG" | tail -n 1 | cut -d: -f1)
        
        if [ ! -z "$CONF_LINE" ]; then
            tail -n +"$CONF_LINE" "$LOG" | head -n 5 | tail -n 3
        fi
    fi
    
    echo ""
    echo "📈 召回率计算:"
    
    # 提取混淆矩阵并计算召回率
    MATRIX=$(grep -A 2 "Confusion matrix:" "$LOG" | tail -n 3 | grep "^\[")
    
    if [ ! -z "$MATRIX" ]; then
        # 提取数字（简化版，假设三类）
        LINE1=$(echo "$MATRIX" | sed -n '1p' | grep -oP '\d+' | tr '\n' ' ')
        LINE2=$(echo "$MATRIX" | sed -n '2p' | grep -oP '\d+' | tr '\n' ' ')
        LINE3=$(echo "$MATRIX" | sed -n '3p' | grep -oP '\d+' | tr '\n' ' ')
        
        # 读取混淆矩阵的对角线元素（正确预测数）
        BENIGN_CORRECT=$(echo "$LINE1" | awk '{print $1}')
        MALIG_CORRECT=$(echo "$LINE2" | awk '{print $2}')
        NORMAL_CORRECT=$(echo "$LINE3" | awk '{print $3}')
        
        # 计算每行的总和（实际样本数）
        BENIGN_TOTAL=$(echo "$LINE1" | awk '{sum=0; for(i=1;i<=NF;i++) sum+=$i; print sum}')
        MALIG_TOTAL=$(echo "$LINE2" | awk '{sum=0; for(i=1;i<=NF;i++) sum+=$i; print sum}')
        NORMAL_TOTAL=$(echo "$LINE3" | awk '{sum=0; for(i=1;i<=NF;i++) sum+=$i; print sum}')
        
        # 计算召回率（百分比）
        if [ ! -z "$BENIGN_TOTAL" ] && [ "$BENIGN_TOTAL" -gt 0 ]; then
            BENIGN_RECALL=$(echo "scale=2; $BENIGN_CORRECT * 100 / $BENIGN_TOTAL" | bc)
            echo "   Benign (良性):    ${BENIGN_RECALL}% (${BENIGN_CORRECT}/${BENIGN_TOTAL})"
        fi
        
        if [ ! -z "$MALIG_TOTAL" ] && [ "$MALIG_TOTAL" -gt 0 ]; then
            MALIG_RECALL=$(echo "scale=2; $MALIG_CORRECT * 100 / $MALIG_TOTAL" | bc)
            echo "   Malignant (恶性): ${MALIG_RECALL}% (${MALIG_CORRECT}/${MALIG_TOTAL})"
        fi
        
        if [ ! -z "$NORMAL_TOTAL" ] && [ "$NORMAL_TOTAL" -gt 0 ]; then
            NORMAL_RECALL=$(echo "scale=2; $NORMAL_CORRECT * 100 / $NORMAL_TOTAL" | bc)
            echo "   Normal (正常):    ${NORMAL_RECALL}% (${NORMAL_CORRECT}/${NORMAL_TOTAL})"
        fi
    fi
    
    echo ""
    echo "⏱️  训练时长:"
    TRAINING_TIME=$(grep "Training time" "$LOG" | tail -n 1 | awk '{print $3}')
    echo "   总时间: ${TRAINING_TIME}"
    
    echo ""
    echo "🛑 早停信息:"
    EARLY_STOP=$(grep "Early stopping triggered" "$LOG" | tail -n 1)
    if [ ! -z "$EARLY_STOP" ]; then
        STOP_EPOCH=$(echo "$EARLY_STOP" | grep -oP 'epoch \K[0-9]+')
        echo "   在 Epoch ${STOP_EPOCH} 触发早停"
    else
        echo "   未触发早停（训练完成全部epoch）"
    fi
    
    echo ""
done

echo "========================================="
echo "📊 三阶段对比总结"
echo "========================================="
echo ""

echo "| 阶段 | 准确率 | Benign召回 | Malignant召回 | Normal召回 |"
echo "|------|--------|-----------|--------------|-----------|"

for i in 1 2 3; do
    LOG="training_phase${i}_*.log"
    LOG_FILE=$(ls -t $LOG 2>/dev/null | head -n 1)
    
    if [ ! -z "$LOG_FILE" ]; then
        ACC=$(grep "Best validation accuracy:" "$LOG_FILE" | tail -n 1 | awk '{print $4}')
        if [ -z "$ACC" ]; then
            ACC=$(grep "Max accuracy:" "$LOG_FILE" | tail -n 1 | awk '{print $3}')
        fi
        
        # 提取最后混淆矩阵并计算召回率（简化版）
        echo "| 阶段${i} | ${ACC} | 计算中... | 计算中... | 计算中... |"
    fi
done

echo ""
echo "💡 建议："
echo "   1. 如果malignant召回率<30%, 考虑在阶段2增加alpha[1]权重"
echo "   2. 如果benign召回率<60%, 考虑降低数据增强强度"
echo "   3. 如果normal召回率很低(<20%), 考虑增加alpha[2]权重"
echo "   4. 如果训练出现'全预测单类'，降低学习率或gamma值"
echo ""
echo "🔍 详细分析："
echo "   查看完整日志: less training_phase3_*.log"
echo "   搜索混淆矩阵: grep -A 3 'Confusion matrix:' training_phase3_*.log"
echo "   查看所有准确率: grep 'Max accuracy:' training_phase*.log"
echo ""

exit 0

