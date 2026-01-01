#!/bin/bash

# BUSI改进训练 - tmux版本
# 自动创建tmux会话，记录带时间戳的日志

SESSION_NAME="busi_train"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="training_improved_${TIMESTAMP}.log"

echo "=========================================="
echo "启动tmux训练会话"
echo "=========================================="
echo "会话名称: $SESSION_NAME"
echo "日志文件: $LOG_FILE"
echo ""
echo "操作提示："
echo "  - 分离会话: Ctrl+B, 然后按 D"
echo "  - 重新连接: tmux attach -t $SESSION_NAME"
echo "  - 查看会话: tmux ls"
echo "=========================================="
echo ""

# 检查会话是否已存在
if tmux has-session -t $SESSION_NAME 2>/dev/null; then
    echo "⚠️  会话 '$SESSION_NAME' 已存在！"
    echo ""
    read -p "是否要杀死旧会话并创建新会话？(y/n): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        tmux kill-session -t $SESSION_NAME
        echo "✅ 已杀死旧会话"
    else
        echo "❌ 取消操作"
        exit 1
    fi
fi

# 创建新的tmux会话并启动训练
tmux new-session -d -s $SESSION_NAME

# 在会话中执行训练命令
tmux send-keys -t $SESSION_NAME "cd /home/guozhong/mydirectory/USFM-master" C-m
tmux send-keys -t $SESSION_NAME "echo '开始训练... 日志: $LOG_FILE'" C-m
tmux send-keys -t $SESSION_NAME "python main.py experiment=task/BUSI_finetune_improved 2>&1 | tee $LOG_FILE" C-m

# 创建第二个窗口用于监控GPU
tmux new-window -t $SESSION_NAME:1 -n "GPU监控"
tmux send-keys -t $SESSION_NAME:1 "watch -n 1 nvidia-smi" C-m

# 切换回第一个窗口
tmux select-window -t $SESSION_NAME:0

# 附加到会话
tmux attach-session -t $SESSION_NAME

