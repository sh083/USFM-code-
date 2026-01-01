#!/bin/bash
# 🎯 V10.1.9 PROGRESSIVE Training Script
# 目标: 在V10.1.8基础上渐进式提升Normal召回率
# 策略: 适度提升Normal权重，维持Benign和Malignant良好表现

# ============================================
# 训练配置 (参数已在configs/experiment/task/BUSI_finetune.yaml中设置)
# ============================================
ALPHA_STRATEGY="v10_1_9_progressive"
FOCAL_GAMMA=3.0
LABEL_SMOOTHING=0.1

# ============================================
# 日志配置
# ============================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_1_9_PROGRESSIVE_${TIMESTAMP}.log"

# ============================================
# 显示配置信息
# ============================================
echo "=========================================="
echo "🎯 V10.1.9 PROGRESSIVE Training"
echo "=========================================="
echo "基于V10.1.8结果:"
echo "  ✅ Benign:    60.2% (目标55%+)"
echo "  ✅ Malignant: 68.2% (目标65%+)"
echo "  ❌ Normal:    34.6% (目标50%+)"
echo ""
echo "Alpha Strategy: ${ALPHA_STRATEGY}"
echo "  - Benign:    0.82x → 0.182 (微调降低)"
echo "  - Malignant: 1.05x → 0.336 (保持)"
echo "  - Normal:    1.20x → 0.482 (适度提升)"
echo ""
echo "Focal Gamma:       ${FOCAL_GAMMA}"
echo "Label Smoothing:   ${LABEL_SMOOTHING}"
echo "Log File:          ${LOG_FILE}"
echo ""
echo "🎯 新目标:"
echo "  - Normal 召回率: 34.6% → 50%+"
echo "  - Benign 召回率: 保持 55%+"
echo "  - Malignant 召回率: 保持 65%+"
echo ""
echo "📊 策略亮点:"
echo "  1. 相比V10.1.7 (Normal 1.30x)，本次更温和 (1.20x)"
echo "  2. 相比V10.1.8 (Normal 1.15x)，略微增强 (1.20x)"
echo "  3. 降低Benign权重以减少Normal误判为Benign"
echo "=========================================="
echo ""

# ============================================
# 执行训练
# ============================================
echo "⏳ Starting training..."
echo ""

# 所有训练参数已在configs/experiment/task/BUSI_finetune.yaml中设置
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
echo ""
echo "📈 Expected improvement:"
echo "   Normal: 34.6% → 50%+"
echo "   Benign: 60.2% → 55%+ (slight decrease acceptable)"
echo "   Malignant: 68.2% → 65%+ (maintain)"
echo "=========================================="

