#!/bin/bash

clear
echo "================================================================"
echo "          🎯 V10 改进版本训练菜单"
echo "================================================================"
echo ""
echo "基于 V10 的分析结果，提供 3 个改进版本："
echo ""
echo "当前 V10 性能："
echo "  ✅ Malignant: 74.2% recall"
echo "  ✅ Normal:    94.7% recall"
echo "  ⚠️  Benign:    28.8% recall (太低)"
echo "  ⚠️  准确率:    51.72%"
echo ""
echo "================================================================"
echo ""
echo "请选择要训练的版本："
echo ""
echo "  1) V10.1 - 平衡版本 (推荐首选) ⭐"
echo "     Alpha: [0.207, 0.380, 0.413]  Gamma: 3.0"
echo "     预期: Benign 40-50%, Malignant 70-75%, Normal 80-90%"
echo "     总准确率: 55-60%"
echo "     适用: 综合诊断、研究评估"
echo ""
echo "  2) V10.2 - 温和版本 (保守选择)"
echo "     Alpha: [0.218, 0.364, 0.418]  Gamma: 2.5"
echo "     预期: Benign 50-60%, Malignant 65-75%, Normal 70-80%"
echo "     总准确率: 58-63%  (最高)"
echo "     适用: 需要高准确率、从V3过渡"
echo ""
echo "  3) V10.3 - 主攻恶性肿瘤 (临床优先)"
echo "     Alpha: [0.203, 0.407, 0.389]  Gamma: 3.0"
echo "     预期: Malignant 78-82% (最高), Benign 35-45%, Normal 85-92%"
echo "     总准确率: 53-58%"
echo "     适用: 癌症筛查、高风险患者"
echo ""
echo "  4) 同时运行所有版本 (需要多GPU或分时段)"
echo ""
echo "  5) 查看详细说明文档"
echo ""
echo "  0) 退出"
echo ""
echo "================================================================"
read -p "请输入选项 [0-5]: " choice

case $choice in
    1)
        echo ""
        echo "🎯 开始训练 V10.1 平衡版本..."
        echo ""
        ./RUN_V10_1_BALANCED.sh
        ;;
    2)
        echo ""
        echo "🎯 开始训练 V10.2 温和版本..."
        echo ""
        ./RUN_V10_2_MODERATE.sh
        ;;
    3)
        echo ""
        echo "🎯 开始训练 V10.3 主攻恶性肿瘤版本..."
        echo ""
        ./RUN_V10_3_FOCUS_MALIGNANT.sh
        ;;
    4)
        echo ""
        echo "🎯 准备同时运行所有版本..."
        echo ""
        read -p "确认要同时运行吗？这需要大量GPU资源 [y/N]: " confirm
        if [[ $confirm == "y" || $confirm == "Y" ]]; then
            echo "启动 V10.1..."
            nohup ./RUN_V10_1_BALANCED.sh > training_V10_1_nohup.log 2>&1 &
            PID1=$!
            echo "  V10.1 PID: $PID1"
            
            sleep 5
            
            echo "启动 V10.2..."
            nohup ./RUN_V10_2_MODERATE.sh > training_V10_2_nohup.log 2>&1 &
            PID2=$!
            echo "  V10.2 PID: $PID2"
            
            sleep 5
            
            echo "启动 V10.3..."
            nohup ./RUN_V10_3_FOCUS_MALIGNANT.sh > training_V10_3_nohup.log 2>&1 &
            PID3=$!
            echo "  V10.3 PID: $PID3"
            
            echo ""
            echo "✅ 所有版本已在后台启动"
            echo ""
            echo "监控命令:"
            echo "  V10.1: tail -f training_V10_1_BALANCED_*.log"
            echo "  V10.2: tail -f training_V10_2_MODERATE_*.log"
            echo "  V10.3: tail -f training_V10_3_FOCUS_MALIGNANT_*.log"
            echo ""
            echo "查看进程: ps aux | grep python"
            echo "停止训练: kill $PID1 $PID2 $PID3"
        else
            echo "已取消"
        fi
        ;;
    5)
        echo ""
        echo "📖 打开详细说明文档..."
        echo ""
        if command -v less &> /dev/null; then
            less V10_IMPROVEMENTS_GUIDE.md
        else
            cat V10_IMPROVEMENTS_GUIDE.md
        fi
        ;;
    0)
        echo ""
        echo "👋 再见！"
        echo ""
        exit 0
        ;;
    *)
        echo ""
        echo "❌ 无效选项，请重新运行"
        echo ""
        exit 1
        ;;
esac

echo ""
echo "================================================================"
echo "训练进程已启动或完成"
echo "================================================================"

