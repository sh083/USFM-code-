#!/usr/bin/env bash
# Run on the server in the same Python/conda environment as the original run.
# Development only: no test-performance evaluation.
set -euo pipefail
cd /home/guozhong/mydirectory/USFM-master
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
python_bin="/home/guozhong/miniconda3/envs/USFM/bin/python"
source_snapshot="/home/guozhong/mydirectory/USFM-master/checkpoints/heart_v18_4_frame448_focal_seed42_retrain_20260912_223420/training_source_snapshot.py"
experiment_root="checkpoints/heart_paper_core_$(date +%Y%m%d_%H%M%S)"
experiment_group="${experiment_root##*/}"
mkdir -p "$experiment_root"
common=(
  --profile paper_v18_2 --mode frame --architecture cbam
  --data_dir /home/guozhong/mydirectory/USFM-master/datasets/heart_split_2_patient_grouped_clean_top_only_v1
  --img_size 448 --epochs 100 --patience 18
  --batch_size 2 --eval_batch_size 4 --grad_accum 4 --workers 4
  --encoder_lr 1e-5 --head_lr 1e-4 --weight_decay 1e-4 --warmup_epochs 5
  --loss_type focal --focal_gamma 1.0 --label_smoothing 0.05
  --class_weights 1.0 1.05 1.05 --complexity_class_weights 1.0 1.1
  --frames_per_patient_epoch 8
  --ema_decay 0.999 --hflip_probability 0.0 --audit_exact_duplicates
  --wandb_mode online
  --wandb_project fetal-echo-3class
  --wandb_entity sh2002083-zhengzhou-university
  --wandb_group "$experiment_group"
  --wandb_log_artifacts
)
full=(
  --hierarchical --hierarchical_weight 0.2
  --hierarchical_consistency_weight 0.05 --hierarchical_fusion_weight 0.25
  --select_fusion_on_validation --validation_fusion_weights 0.0 0.1 0.25 0.5
)
run_arm() {
  local arm="$1"
  shift
  "$python_bin" "$source_snapshot" "${common[@]}" \
    --run_dir "$experiment_root/$arm" \
    --wandb_notes "Core ablation arm: $arm" \
    --wandb_tags core-ablation "$arm" \
    "$@" 2>&1 | tee "$experiment_root/$arm.log"
}
# F: existing seed 42 is retained in its original directory.
run_arm F_full_extra_seeds --seeds 123 2026 "${full[@]}"
# B0: controlled plain ConvNeXt backbone with the same shared classifier/training recipe.
run_arm B0_plain --seeds 42 123 2026 --architecture plain --no_hierarchical --hierarchical_weight 0 --hierarchical_consistency_weight 0 --hierarchical_fusion_weight 0 --no-select_fusion_on_validation --validation_fusion_weights 0
# B1: B0 + CBAM.
run_arm B1_cbam --seeds 42 123 2026 --no_hierarchical --hierarchical_weight 0 --hierarchical_consistency_weight 0 --hierarchical_fusion_weight 0 --no-select_fusion_on_validation --validation_fusion_weights 0
# B2: hierarchy without consistency regularization.
run_arm B2_hierarchy_no_consistency --seeds 42 123 2026 "${full[@]}" --hierarchical_consistency_weight 0
# C: full model with CE instead of focal; weights and smoothing remain the same.
run_arm C_full_cross_entropy --seeds 42 123 2026 "${full[@]}" --loss_type cross_entropy
