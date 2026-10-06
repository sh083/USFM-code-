#!/usr/bin/env bash
set -euo pipefail
cd /home/guozhong/mydirectory/USFM-master
loss=${1:-cross_entropy}
if [[ $# -gt 0 ]]; then shift; fi
case "$loss" in focal|cross_entropy) ;; *) echo 'Use focal or cross_entropy' >&2; exit 2;; esac
seeds=("$@")
if [[ ${#seeds[@]} -eq 0 ]]; then seeds=(42); fi
mkdir -p checkpoints
exec 9>checkpoints/v18_4_frame_gpu0.lock
flock -n 9 || { echo 'Another V18.4 launcher is running.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=0
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || { echo 'Seeds must be nonnegative integers' >&2; exit 2; }
    run_dir="checkpoints/heart_v18_4_frame448_${loss}_seed${seed}"
    [[ -f "$run_dir/development_validation_only_report.json" ]] && continue
    resume_args=()
    [[ -f "$run_dir/config.json" ]] && resume_args=(--resume)
    /home/guozhong/miniconda3/envs/USFM/bin/python -u \
      train_heart_sci_level_v18_4_frame_generalization.py \
      --profile paper_v18_2 --mode frame --architecture cbam --img_size 448 \
      --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
      --loss_type "$loss" --focal_gamma 1 --label_smoothing 0.05 \
      --class_weights 1 1.05 1.05 --frames_per_patient_epoch 8 \
      --batch_size 2 --eval_batch_size 4 --grad_accum 4 --workers 4 \
      --encoder_lr 0.00001 --head_lr 0.0001 --weight_decay 0.0001 \
      --ema_decay 0.999 --hierarchical_weight 0.2 \
      --hierarchical_consistency_weight 0.05 --complexity_class_weights 1 1.1 \
      --hierarchical_fusion_weight 0.25 --validation_fusion_weights 0 0.1 0.25 0.5 \
      --epochs 100 --patience 18 --seeds "$seed" --run_dir "$run_dir" \
      --wandb_mode online --wandb_project fetal-echo-3class \
      --wandb_entity sh2002083-zhengzhou-university \
      --wandb_group v18_4_frame_loss_control --wandb_tags v18.4 frame "$loss" \
      "${resume_args[@]}" \
      2>&1 | tee -a "train_v18_4_frame448_${loss}_seed${seed}.log"
done
