#!/bin/bash

# 🎯 渐进式三阶段训练脚本
# 解决模式崩溃和不稳定问题

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PROJECT_DIR="/home/guozhong/mydirectory/USFM-master"

cd "${PROJECT_DIR}"

echo "========================================="
echo "🚀 开始渐进式三阶段训练"
echo "========================================="
echo ""

# ============================================
# 阶段1: 基础稳定训练 (30 epochs)
# ============================================
echo "📍 阶段1: 基础稳定训练"
echo "   目标: 验证准确率 42-45%, 三类召回率均衡"
echo "   Alpha: [0.33, 0.33, 0.34] (均衡)"
echo "   数据增强: 轻度"
echo "   Learning rate: 5e-5"
echo "----------------------------------------"

LOG_PHASE1="training_phase1_${TIMESTAMP}.log"
python main.py experiment=task/BUSI_finetune_phase1 2>&1 | tee "${LOG_PHASE1}"

echo ""
echo "✅ 阶段1训练完成！"
echo "   日志文件: ${LOG_PHASE1}"
echo ""

# 查找阶段1最佳checkpoint
PHASE1_CHECKPOINT=$(find outputs/2025-*/*phase1* -name "*.ckpt" 2>/dev/null | head -n 1)

if [ -z "$PHASE1_CHECKPOINT" ]; then
    echo "⚠️  警告: 未找到阶段1的checkpoint！"
    echo "   请检查训练是否成功完成。"
    echo "   如果需要手动继续，请修改 configs/experiment/task/BUSI_finetune_phase2.yaml"
    echo "   中的 resume_from 参数指向阶段1的最佳checkpoint。"
    echo ""
    read -p "是否继续阶段2？(y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ 找到阶段1 checkpoint: ${PHASE1_CHECKPOINT}"
    echo ""
fi

# ============================================
# 阶段2: 强化Malignant训练 (50 epochs)
# ============================================
echo "📍 阶段2: 强化Malignant训练"
echo "   目标: 验证准确率 50-55%, malignant召回率 30%+"
echo "   Alpha: [0.30, 0.40, 0.30] (倾向malignant)"
echo "   数据增强: 中等"
echo "   Learning rate: 1e-4"
if [ ! -z "$PHASE1_CHECKPOINT" ]; then
    echo "   从checkpoint继续: ${PHASE1_CHECKPOINT}"
fi
echo "----------------------------------------"

LOG_PHASE2="training_phase2_${TIMESTAMP}.log"
python main.py experiment=task/BUSI_finetune_phase2 2>&1 | tee "${LOG_PHASE2}"

echo ""
echo "✅ 阶段2训练完成！"
echo "   日志文件: ${LOG_PHASE2}"
echo ""

# 查找阶段2最佳checkpoint
PHASE2_CHECKPOINT=$(find outputs/2025-*/*phase2* -name "*.ckpt" 2>/dev/null | head -n 1)

if [ -z "$PHASE2_CHECKPOINT" ]; then
    echo "⚠️  警告: 未找到阶段2的checkpoint！"
    echo "   请检查训练是否成功完成。"
    echo ""
    read -p "是否继续阶段3？(y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ 找到阶段2 checkpoint: ${PHASE2_CHECKPOINT}"
    echo ""
fi

# ============================================
# 阶段3: 精细调优 (50 epochs)
# ============================================
echo "📍 阶段3: 精细调优"
echo "   目标: 验证准确率 55-58%, malignant召回率 35%+"
echo "   Alpha: [0.32, 0.38, 0.30] (精细平衡)"
echo "   数据增强: 完全"
echo "   Learning rate: 5e-5"
if [ ! -z "$PHASE2_CHECKPOINT" ]; then
    echo "   从checkpoint继续: ${PHASE2_CHECKPOINT}"
fi
echo "----------------------------------------"

LOG_PHASE3="training_phase3_${TIMESTAMP}.log"
python main.py experiment=task/BUSI_finetune_phase3 2>&1 | tee "${LOG_PHASE3}"

echo ""
echo "✅ 阶段3训练完成！"
echo "   日志文件: ${LOG_PHASE3}"
echo ""

# ============================================
# 总结报告
# ============================================
echo "========================================="
echo "🎉 渐进式三阶段训练全部完成！"
echo "========================================="
echo ""
echo "📊 训练日志："
echo "   阶段1: ${LOG_PHASE1}"
echo "   阶段2: ${LOG_PHASE2}"
echo "   阶段3: ${LOG_PHASE3}"
echo ""
echo "📁 Checkpoint位置："
if [ ! -z "$PHASE1_CHECKPOINT" ]; then
    echo "   阶段1: ${PHASE1_CHECKPOINT}"
fi
if [ ! -z "$PHASE2_CHECKPOINT" ]; then
    echo "   阶段2: ${PHASE2_CHECKPOINT}"
fi
echo "   阶段3: 请查看 outputs/2025-*/*phase3*/*.ckpt"
echo ""
echo "🔍 下一步："
echo "   1. 查看各阶段的混淆矩阵，确认召回率是否提升"
echo "   2. 如果阶段3效果不理想，可以调整alpha权重再次训练"
echo "   3. 使用最佳模型进行测试集评估"
echo ""
echo "💡 分析命令："
echo "   grep 'Best validation accuracy' ${LOG_PHASE1} ${LOG_PHASE2} ${LOG_PHASE3}"
echo "   grep 'Confusion matrix:' ${LOG_PHASE3} -A 3 | tail -n 4"
echo ""

exit 0

