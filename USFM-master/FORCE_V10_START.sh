#!/bin/bash

echo "=========================================="
echo "🚀🚀🚀 强制启动V10训练 🚀🚀🚀"
echo "=========================================="
echo ""

# 1. 彻底清理所有缓存
echo "【Step 1】彻底清理缓存..."
find . -type d -name "__pycache__" -print0 | xargs -0 rm -rf 2>/dev/null
find . -type d -name ".ipynb_checkpoints" -print0 | xargs -0 rm -rf 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name "*.pyo" -delete 2>/dev/null
find . -name "*.so" -delete 2>/dev/null
rm -rf .hydra 2>/dev/null
rm -rf outputs/.hydra 2>/dev/null
echo "✅ 缓存清理完成"
echo ""

# 2. 清理checkpoint
echo "【Step 2】清理旧checkpoint..."
rm -rf outputs/2025-*/
echo "✅ Checkpoint清理完成"
echo ""

# 3. 验证配置文件
echo "【Step 3】验证配置文件..."
if grep -q "alpha_strategy: anti_collapse" configs/experiment/task/BUSI_finetune.yaml; then
    echo "✅ 配置文件正确: alpha_strategy = anti_collapse"
else
    echo "❌ 配置文件错误！"
    exit 1
fi

if grep -q "focal_gamma: 3.0" configs/experiment/task/BUSI_finetune.yaml; then
    echo "✅ 配置文件正确: focal_gamma = 3.0"
else
    echo "❌ 配置文件错误！"
    exit 1
fi
echo ""

# 4. 生成时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_FORCED_V10_${TIMESTAMP}.log"

echo "【Step 4】开始训练..."
echo "  日志文件: ${LOG_FILE}"
echo "  预期: alpha_strategy = anti_collapse"
echo "  预期: focal_gamma = 3.0"
echo ""
echo "=========================================="
echo ""

# 5. 运行训练（使用绝对路径）
cd /home/guozhong/mydirectory/USFM-master
python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "✅ 训练完成！"
echo "=========================================="
echo ""

# 6. 验证结果
echo "【验证结果】:"
if grep -q "ANTI-COLLAPSE" "${LOG_FILE}"; then
    echo "✅ ✅ ✅ V10策略已生效！"
elif grep -q "V3-EXACT" "${LOG_FILE}"; then
    echo "❌ ❌ ❌ 仍然使用V3策略！"
    echo ""
    echo "请提供以下信息给开发者："
    echo "1. Python版本: $(python --version)"
    echo "2. 配置文件内容:"
    grep "alpha_strategy" configs/experiment/task/BUSI_finetune.yaml
    echo "3. 训练日志中的策略:"
    grep "alpha strategy" "${LOG_FILE}"
else
    echo "⚠️  无法确定使用的策略"
fi

echo ""
echo "查看完整日志: cat ${LOG_FILE}"

