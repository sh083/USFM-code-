#!/usr/bin/env bash
set -euo pipefail
# Usage: bash run_figure4.sh DATA_DIR NEW_SUITE_DIR [train|all]
# "train" generates validation figure; "all" also freezes and evaluates internal test.
DATA_DIR="${1:?Provide the patient-grouped dataset directory}"
SUITE_DIR="${2:?Provide a NEW output suite directory}"
PHASE="${3:-train}"
if [[ "$PHASE" != train && "$PHASE" != all ]]; then
  echo 'Third argument must be train or all' >&2
  exit 2
fi
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${FIGURE4_PYTHON:-python}"
ENTRY="$CODE_DIR/train_heart_sci_level_v18_4_ablation.py"
WANDB_GROUP="${FIGURE4_WANDB_GROUP:-v18.4-figure4}"
if [[ ! -f "$SUITE_DIR/protocol.json" ]]; then
  "$PYTHON_BIN" "$ENTRY" init --data-dir "$DATA_DIR" --suite "$SUITE_DIR" --wandb-group "$WANDB_GROUP"
fi
"$PYTHON_BIN" "$ENTRY" publish-code --output-dir "$SUITE_DIR/code_upload" --wandb-group "$WANDB_GROUP" || echo 'Code upload failed; source remains local. Retry publish-code later.' >&2
if [[ ! -f "$SUITE_DIR/frozen.json" ]]; then
  "$PYTHON_BIN" "$ENTRY" train --suite "$SUITE_DIR" --resume
fi
if [[ "$PHASE" == all ]]; then
  "$PYTHON_BIN" "$ENTRY" finalize --suite "$SUITE_DIR"
fi
