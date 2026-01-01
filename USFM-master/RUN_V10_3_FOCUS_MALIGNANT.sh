#!/bin/bash

echo "=========================================="
echo "🎯 V10.3 主攻恶性肿瘤版本训练"
echo "=========================================="
echo ""
echo "改进策略:"
echo "  临床优先：确保恶性肿瘤（最危险）高召回率："
echo "  - Benign 权重调整: 0.8x → 0.9x"
echo "  - Malignant 权重调整: 1.2x → 1.25x (进一步提升)"
echo "  - Normal 权重: 1.0x → 0.95x (略微降低)"
echo "  - Gamma: 3.0 (保持强难样本关注)"
echo ""
echo "预期改进:"
echo "  ✅ Malignant recall: 74% → 78-82% (最高优先级)"
echo "  ✅ Benign recall: 28.8% → 35-45%"
echo "  ✅ Normal recall: 95% → 85-92%"
echo "  ✅ 总准确率: 51.72% → 53-58%"
echo ""
echo "Alpha 权重对比:"
echo "  V10:   [0.184, 0.398, 0.418]"
echo "  V10.3: [0.203, 0.407, 0.389]  ← malignant 最高"
echo ""
echo "适用场景:"
echo "  ⭐ 癌症筛查（宁可误报，不能漏报）"
echo "  ⭐ 高风险患者群体"
echo "  ⭐ 初筛阶段"
echo ""

# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM

# 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_V10_3_FOCUS_MALIGNANT_${TIMESTAMP}.log"

echo "开始训练..."
echo "  日志: ${LOG_FILE}"
echo ""
echo "=========================================="
echo "预计训练时间: ~2小时（早停 patience=30）"
echo ""
echo "验证命令:"
echo "  tail -100 ${LOG_FILE} | grep -E 'alpha strategy|Alpha weights|Gamma:'"
echo "=========================================="
echo ""

# 运行训练
cd /home/guozhong/mydirectory/USFM-master
python main.py \
    experiment=task/BUSI_finetune \
    +train.alpha_strategy=v10_3_focus_malignant \
    +train.focal_gamma=3.0 \
    +train.early_stop_patience=30 \
    +train.use_focal_loss=true \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练结束"
echo "=========================================="

