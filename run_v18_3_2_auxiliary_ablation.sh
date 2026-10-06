#!/usr/bin/env bash
set -euo pipefail
cd /home/guozhong/mydirectory/USFM-master
mkdir -p checkpoints
exec 9>checkpoints/v18_3_2_auxiliary.lock
flock -n 9 || { echo 'The auxiliary comparison is already running.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=0
frame_run=checkpoints/heart_3class_v18_2_patient_grouped_clean_frame448_gpu0_seed42
[[ -f "$frame_run/development_validation_only_report.json" ]] || exit 1
for treatment in auxiliary_on auxiliary_off; do
    auxiliary_weight=0.2
    consistency_weight=0.05
    if [[ "$treatment" == auxiliary_off ]]; then
        auxiliary_weight=0
        consistency_weight=0
    fi
    run_dir="checkpoints/heart_v18_3_2_attention_${treatment}_seed42"
    [[ -f "$run_dir/development_validation_only_report.json" ]] && continue
    resume_args=()
    [[ -f "$run_dir/config.json" ]] && resume_args=(--resume)
    /home/guozhong/miniconda3/envs/USFM/bin/python -u \
      train_heart_sci_level_v18_3_2_fullframe_feature_mil.py \
      --profile paper_v18_2 --mode mil --pooling attention \
      --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1 \
      --frame_checkpoint "$frame_run/seed_42/best_patient_score.pth" \
      --feature_cache_dir checkpoints/full_frame_feature_cache \
      --feature_batch_size 4 --batch_size 1 --grad_accum 8 \
      --mil_unfreeze_epoch -1 --head_lr 0.00003 --ema_decay 0 \
      --hierarchical_weight "$auxiliary_weight" \
      --hierarchical_consistency_weight "$consistency_weight" \
      --hierarchical_fusion_weight 0 --validation_fusion_weights 0 \
      --epochs 60 --patience 15 --seeds 42 --workers 0 \
      --run_dir "$run_dir" \
      --wandb_mode online --wandb_project fetal-echo-3class \
      --wandb_entity sh2002083-zhengzhou-university \
      --wandb_group v18_3_2_auxiliary_ablation --wandb_tags v18.3.2 "$treatment" \
      "${resume_args[@]}" \
      2>&1 | tee -a "train_v18_3_2_attention_${treatment}_seed42.log"
done
