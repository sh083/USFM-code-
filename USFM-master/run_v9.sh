#!/bin/bash

# V9训练脚本 - 提升malignant召回率
# 改进: gamma=2.5 + 增强数据增强

PROJECT_DIR="/home/guozhong/mydirectory/USFM-master"
LOG_FILE="training_v9_$(date +%Y%m%d_%H%M%S).log"

echo "========================================="
echo "🚀 启动V9训练"
echo "========================================="
echo ""
echo "改进点:"
echo "  1. Focal Loss gamma: 2.0 → 2.5"
echo "  2. 数据增强: 增加模糊和锐化"
echo "  3. Alpha权重: 保持V8成功配置"
echo ""
echo "目标:"
echo "  - 总准确率: 54-56%"
echo "  - malignant召回率: 32-38% (从23%提升)"
echo "  - benign召回率: 70-75%"
echo ""
echo "========================================="
echo ""

cd ${PROJECT_DIR}

# 检查是否有V8的checkpoint
if [ -d "outputs/2025-10-31/21-34-57" ]; then
    echo "⚠️  发现V8的checkpoint，是否清除？"
    echo "   路径: outputs/2025-10-31/21-34-57/"
    echo ""
    read -p "   清除旧checkpoint? (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  清除旧checkpoint..."
        rm -rf outputs/2025-10-31/21-34-57/
        echo "✅ 清除完成"
    else
        echo "⚠️  保留旧checkpoint，训练将从中恢复"
    fi
    echo ""
fi

echo "========================================="
echo "🏃 开始训练..."
echo "📝 日志文件: ${LOG_FILE}"
echo "========================================="
echo ""

# 启动训练
python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "========================================="
echo "✅ 训练完成！"
echo "========================================="
echo ""
echo "下一步:"
echo "  1. 查看日志: ${LOG_FILE}"
echo "  2. 重点关注 Epoch 13 的混淆矩阵"
echo "  3. 检查 malignant 召回率是否>30%"
echo ""
echo "分析命令:"
echo "  grep 'Epoch 13' ${LOG_FILE} -A 20"
echo "  grep 'Best validation accuracy' ${LOG_FILE}"
echo ""

