#!/usr/bin/env bash
set -euo pipefail
# Creates a new date-stamped suite, terminal log and W&B group.
# Usage: bash run_figure4_dated.sh [train|all] [YYYYMMDD_HHMMSS]
PHASE="${1:-train}"
RUN_TAG="${2:-$(date '+%Y%m%d_%H%M%S')}"
if [[ ! "$RUN_TAG" =~ ^[0-9]{8}_[0-9]{6}$ ]]; then
  echo 'RUN_TAG must use YYYYMMDD_HHMMSS' >&2
  exit 2
fi
PROJECT_ROOT="${FIGURE4_PROJECT_ROOT:-/home/guozhong/mydirectory/USFM-master}"
DATA_DIR="${FIGURE4_DATA_DIR:-$PROJECT_ROOT/datasets/heart_split_2_patient_grouped_clean_top_only_v1}"
OUTPUT_ROOT="${FIGURE4_OUTPUT_ROOT:-$PROJECT_ROOT/checkpoints}"
LOG_ROOT="${FIGURE4_LOG_ROOT:-$PROJECT_ROOT/logs}"
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUITE_DIR="$OUTPUT_ROOT/heart_v18_4_figure4_${RUN_TAG}"
LOG_FILE="$LOG_ROOT/heart_v18_4_figure4_${RUN_TAG}.log"
mkdir -p "$LOG_ROOT" "$OUTPUT_ROOT"
export FIGURE4_WANDB_GROUP="v18.4-figure4-${RUN_TAG}"
export FIGURE4_PYTHON="${FIGURE4_PYTHON:-/home/guozhong/miniconda3/envs/USFM/bin/python}"
{
  printf 'run_tag=%s\n' "$RUN_TAG"
  printf 'started_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'host=%s\n' "$(hostname)"
  printf 'code_dir=%s\n' "$CODE_DIR"
  printf 'data_dir=%s\n' "$DATA_DIR"
  printf 'suite_dir=%s\n' "$SUITE_DIR"
  printf 'wandb_group=%s\n' "$FIGURE4_WANDB_GROUP"
  bash "$CODE_DIR/run_figure4.sh" "$DATA_DIR" "$SUITE_DIR" "$PHASE"
  printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
} 2>&1 | tee -a "$LOG_FILE"
printf 'SUITE_DIR=%s\nLOG_FILE=%s\nWANDB_GROUP=%s\n' "$SUITE_DIR" "$LOG_FILE" "$FIGURE4_WANDB_GROUP"
