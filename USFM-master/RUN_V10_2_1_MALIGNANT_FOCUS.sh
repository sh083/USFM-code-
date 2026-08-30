#!/bin/bash
# 🎯 V10.2.1 MALIGNANT-FOCUS Training Script
# 目标: 在V10.1.9基础上进一步提升Malignant召回率
# 策略: 渐进式强化Malignant权重，同时保持Normal和Benign高性能

# ============================================
# 训练配置
# ============================================
ALPHA_STRATEGY="v10_2_1_malignant_focus"
FOCAL_GAMMA=3.0
LABEL_SMOOTHING=0.1

# ============================================
# 日志配置
# ============================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_2_1_MALIGNANT_FOCUS_${TIMESTAMP}.log"

# ============================================
# 显示配置信息
# ============================================
echo "=========================================="
echo "🎯 V10.2.1 MALIGNANT-FOCUS Training"
echo "=========================================="
echo ""
echo "📊 V10.1.9 结果回顾 (基线):"
echo "  ✅ 整体准确率: 88.98%"
echo "  ✅ Benign:    90.8% (79/87)"
echo "  ⚠️  Malignant: 72.7% (48/66)  ← 18个假阴性需改进"
echo "  ✅ Normal:    100%  (83/83)"
echo ""
echo "🔍 核心问题:"
echo "  - 18个Malignant被误判为Benign"
echo "  - 假阴性率27.3% (医学上需降低)"
echo "  - Benign-Malignant边界需要增强"
echo ""
echo "=========================================="
echo "Alpha Strategy: ${ALPHA_STRATEGY}"
echo ""
echo "📅 三阶段渐进式调整:"
echo ""
echo "  Stage 0 (Epoch 0-14):"
echo "    - Benign:    0.70x → ~0.169 (降低)"
echo "    - Malignant: 1.00x → ~0.242 (保持)"
echo "    - Normal:    1.35x → ~0.589 (大幅提升)"
echo "    - 目的: 确保Normal特征充分学习"
echo ""
echo "  Stage 1 (Epoch 15-34):"
echo "    - Benign:    0.82x → ~0.198 (适度降低)"
echo "    - Malignant: 1.15x → ~0.278 (强化提升) 🔥"
echo "    - Normal:    1.10x → ~0.524 (保持高位)"
echo "    - 目的: 强化Malignant识别能力"
echo ""
echo "  Stage 2 (Epoch 35+):"
echo "    - Benign:    0.90x → ~0.217 (温和调整)"
echo "    - Malignant: 1.18x → ~0.286 (持续强化) 🔥"
echo "    - Normal:    1.00x → ~0.497 (稳定平衡)"
echo "    - 目的: 平衡稳定，保持三类协调"
echo ""
echo "Focal Gamma:       ${FOCAL_GAMMA}"
echo "Label Smoothing:   ${LABEL_SMOOTHING}"
echo "Log File:          ${LOG_FILE}"
echo ""
echo "🎯 新目标:"
echo "  - Malignant 召回率: 72.7% → 80%+ (主要优化目标)"
echo "  - Normal 召回率: 100% → 95%+ (可接受小幅降低)"
echo "  - Benign 召回率: 90.8% → 85%+ (可接受小幅降低)"
echo "  - 整体准确率: 保持 85%+ (稳定高水平)"
echo ""
echo "💡 策略亮点:"
echo "  1. Stage 1强化Malignant权重 (1.15x)"
echo "  2. Stage 2持续强化Malignant (1.18x)"
echo "  3. 全程保持Normal高权重，防止崩溃"
echo "  4. 适度降低Benign，增强类别区分度"
echo ""
echo "⚠️  预期风险:"
echo "  - Benign召回率可能从90.8%降至85%左右"
echo "  - Normal召回率可能从100%降至95%左右"
echo "  - 这是为了降低Malignant假阴性的必要代价"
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
echo "📈 重点关注指标:"
echo "   1. Malignant召回率是否达到80%+"
echo "   2. 假阴性数量是否从18个降低"
echo "   3. Normal召回率是否保持在95%+"
echo "   4. 整体准确率是否保持在85%+"
echo ""
echo "🔄 如果效果不理想:"
echo "   - Malignant提升不够: 考虑进一步增加Stage 1/2的权重"
echo "   - Normal/Benign下降太多: 考虑减小调整幅度"
echo "   - 整体准确率下降: 可能需要回退到V10.1.9"
echo "=========================================="

