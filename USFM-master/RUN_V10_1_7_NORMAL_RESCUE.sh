#!/bin/bash
# 🎯 V10.1.7 NORMAL RESCUE Training Script
# 目标: 解决Normal召回率暴跌问题 (从94.7%跌至30.8%)
# 策略: 大幅提升Normal权重，降低Benign权重，减少Normal被误判为Benign

# ============================================
# 训练配置
# ============================================
ALPHA_STRATEGY="v10_1_7_normal_rescue"
FOCAL_GAMMA=3.0
LABEL_SMOOTHING=0.1

# ============================================
# 日志配置
# ============================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_7_NORMAL_RESCUE_${TIMESTAMP}.log"

# ============================================
# 显示配置信息
# ============================================
echo "=========================================="
echo "🎯 V10.1.7 NORMAL RESCUE Training"
echo "=========================================="
echo "Alpha Strategy: ${ALPHA_STRATEGY}"
echo "  - Benign:    0.75x → 0.167 (大幅降低)"
echo "  - Malignant: 0.95x → 0.306 (适度降低)"
echo "  - Normal:    1.30x → 0.527 (大幅提升)"
echo ""
echo "Focal Gamma:       ${FOCAL_GAMMA}"
echo "Label Smoothing:   ${LABEL_SMOOTHING}"
echo "Log File:          ${LOG_FILE}"
echo ""
echo "🎯 目标:"
echo "  - Normal 召回率: 30.8% → 70%+"
echo "  - Malignant 召回率: 保持 65%+"
echo "  - Benign 召回率: 可接受降低"
echo "=========================================="
echo ""

# ============================================
# 执行训练
# ============================================
echo "⏳ Starting training..."
echo ""

# 注意: alpha_strategy已在配置文件中设置为v10_1_7_normal_rescue
python main.py \
    experiment=task/BUSI_finetune \
    2>&1 | tee ${LOG_FILE}

# ============================================
# 训练完成
# ============================================
echo ""
echo "=========================================="
echo "✅ Training Completed"
echo "=========================================="
echo "Log file: ${LOG_FILE}"
echo ""
echo "📊 To analyze results:"
echo "   grep 'Max accuracy' ${LOG_FILE}"
echo "   grep 'Confusion matrix' ${LOG_FILE} | tail -1"
echo "=========================================="

