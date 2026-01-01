#!/bin/bash
# 🎯 V10.2.0 STABLE Training Script
# 目标: 解决V10.1.9的Normal召回率崩溃问题 (15.4%)
# 策略: 采用单一稳定的alpha权重，避免渐进式调整的副作用

# ============================================
# 训练配置
# ============================================
ALPHA_STRATEGY="v10_2_0_stable"
FOCAL_GAMMA=3.0
LABEL_SMOOTHING=0.1

# ============================================
# 日志配置
# ============================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_2_0_STABLE_${TIMESTAMP}.log"

# ============================================
# 显示配置信息
# ============================================
echo "=========================================="
echo "🎯 V10.2.0 STABLE Training"
echo "=========================================="
echo ""
echo "📊 V10.1.9 结果回顾:"
echo "  ✅ Benign:    81.8% (72/88)"
echo "  ✅ Malignant: 63.6% (42/66)"
echo "  ❌ Normal:    15.4% (4/26)  ← 21个被误判为Benign!"
echo "  📈 整体准确率: 65.56%"
echo ""
echo "🔍 问题分析:"
echo "  1. 渐进式策略的第一阶段过于激进"
echo "  2. Normal权重 1.30x 导致模型学习错误模式"
echo "  3. 后续阶段无法纠正已形成的偏见"
echo ""
echo "=========================================="
echo "Alpha Strategy: ${ALPHA_STRATEGY}"
echo "  - Benign:    0.88x → 0.213 (适度降低)"
echo "  - Malignant: 1.10x → 0.266 (略微提升)"
echo "  - Normal:    1.08x → 0.261 (温和提升)"
echo ""
echo "Focal Gamma:       ${FOCAL_GAMMA}"
echo "Label Smoothing:   ${LABEL_SMOOTHING}"
echo "Log File:          ${LOG_FILE}"
echo ""
echo "🎯 新目标:"
echo "  - Benign 召回率: 70%+ (略降但仍优秀)"
echo "  - Malignant 召回率: 60%+ (保持稳定)"
echo "  - Normal 召回率: 40%+ (大幅提升!)"
echo "  - 整体准确率: 60%+ (保持高水平)"
echo ""
echo "💡 策略优势:"
echo "  1. 单一稳定权重，避免训练过程中的策略切换"
echo "  2. 三类权重接近均衡 (0.213, 0.266, 0.261)"
echo "  3. 适度提升Normal，避免被Benign吞噬"
echo "=========================================="
echo ""

# ============================================
# 执行训练
# ============================================
echo "⏳ Starting training..."
echo ""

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
echo "📈 Expected improvements:"
echo "   Normal: 15.4% → 40%+ (主要优化目标)"
echo "   Benign: 81.8% → 70%+ (可接受降低)"
echo "   Malignant: 63.6% → 60%+ (保持稳定)"
echo "=========================================="

