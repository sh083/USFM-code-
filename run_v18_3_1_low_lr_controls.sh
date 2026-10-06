#!/usr/bin/env bash
set -euo pipefail
cd /home/guozhong/mydirectory/USFM-master
frame_run=/home/guozhong/mydirectory/USFM-master/checkpoints/heart_3class_v18_2_patient_grouped_clean_frame448_gpu0_seed42
if [[ ! -f "$frame_run/development_validation_only_report.json" ]]; then
    printf '%s\n' 'The V18.2 frame development run is not complete. Finish it before launching the controls.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=0
exec 9>checkpoints/v18_3_1_low_lr.lock
flock -n 9 || { echo 'This comparison is already running.' >&2; exit 1; }
for pooling in mean attention; do
    run_dir="checkpoints/heart_v18_3_1_fullframe_${pooling}_lr3e5_seed42"
    if [[ -f "$run_dir/development_validation_only_report.json" ]]; then
        continue
    fi
    resume_args=()
    if [[ -f "$run_dir/config.json" ]]; then
        resume_args=(--resume)
    fi
    /home/guozhong/miniconda3/envs/USFM/bin/python -u \
      train_heart_sci_level_v18_3_1_fullframe_feature_mil.py \
      --profile paper_v18_2 --mode mil --pooling "$pooling" \
      --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
      --frame_checkpoint "$frame_run/seed_42/best_patient_score.pth" \
      --feature_cache_dir checkpoints/full_frame_feature_cache \
      --feature_batch_size 4 --batch_size 1 --grad_accum 8 \
      --mil_unfreeze_epoch -1 --head_lr 0.00003 --ema_decay 0 \
      --epochs 60 --patience 15 --seeds 42 --workers 0 \
      --run_dir "$run_dir" \
      --wandb_mode online --wandb_project fetal-echo-3class \
      --wandb_entity sh2002083-zhengzhou-university \
      --wandb_group v18_3_1_low_lr_controls --wandb_tags v18.3.1 fullframe low_lr "$pooling" \
      "${resume_args[@]}" \
      2>&1 | tee -a "train_v18_3_1_fullframe_${pooling}_lr3e5_seed42.log"
done
