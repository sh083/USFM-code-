#!/bin/bash

echo "========================================"
echo "🚨 紧急修复: 彻底清理所有缓存并重新训练"
echo "========================================"
echo ""

# 1. 停止所有正在运行的 Python 进程
echo "1️⃣ 停止所有 Python 训练进程..."
pkill -f "main.py" 2>/dev/null
sleep 2
echo "   ✅ Python 进程已停止"
echo ""

# 2. 彻底清理所有缓存
echo "2️⃣ 清理所有缓存..."
echo "   - 清理 Python 字节码缓存 (__pycache__)"
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name "*.pyo" -delete 2>/dev/null
echo "   - 清理 Hydra 缓存 (.hydra)"
rm -rf .hydra 2>/dev/null
echo "   - 清理旧的输出目录"
rm -rf outputs/2025-11-01/* 2>/dev/null
echo "   ✅ 所有缓存已清理"
echo ""

# 3. 验证配置文件
echo "3️⃣ 验证配置文件..."
if grep -q "alpha_strategy: anti_collapse" configs/experiment/task/BUSI_finetune.yaml; then
    echo "   ✅ 配置文件包含 alpha_strategy: anti_collapse"
else
    echo "   ❌ 配置文件错误！"
    exit 1
fi

if grep -q "focal_gamma: 3.0" configs/experiment/task/BUSI_finetune.yaml; then
    echo "   ✅ 配置文件包含 focal_gamma: 3.0"
else
    echo "   ❌ 配置文件错误！"
    exit 1
fi
echo ""

# 4. 重新加载 Python 环境
echo "4️⃣ 激活 Conda 环境..."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate USFM
echo "   ✅ 环境已激活"
echo ""

# 5. 创建日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_EMERGENCY_FIX_${TIMESTAMP}.log"

echo "5️⃣ 开始训练..."
echo "   配置: experiment=task/BUSI_finetune"
echo "   Alpha策略: anti_collapse (强制生效)"
echo "   Gamma: 3.0"
echo "   日志文件: ${LOG_FILE}"
echo ""
echo "========================================"
echo "训练即将开始，请等待约1分钟后检查日志"
echo "检查命令: grep 'alpha strategy' ${LOG_FILE}"
echo "========================================"
echo ""

# 6. 运行训练（使用 conda run 确保环境正确）
conda run -n USFM python main.py experiment=task/BUSI_finetune 2>&1 | tee "${LOG_FILE}"

echo ""
echo "========================================"
echo "训练结束"
echo "========================================"

