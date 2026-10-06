#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STAMP="${1:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
[[ "$STAMP" =~ ^[0-9]{8}_[0-9]{6}$ ]] || { echo 'Date stamp must be YYYYMMDD_HHMMSS'; exit 2; }
PROJECT="/home/guozhong/mydirectory/USFM-master"
PYTHON="${FIGURE5_PYTHON:-/home/guozhong/miniconda3/envs/USFM/bin/python}"
SOURCE="${FIGURE4_SOURCE:-$PROJECT/heart_v18_4_figure4_suite_20260925_235249}"
SUITE="${FIGURE4_SUITE:-$PROJECT/checkpoints/heart_v18_4_figure4_20260925_235249}"
OUT="$PROJECT/checkpoints/heart_v18_4_figure5_steps123_$STAMP"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[[ -x "$PYTHON" && -f "$SOURCE/engine.py" && -f "$SUITE/frozen.json" ]] || { echo 'Missing Python, original source or frozen suite. Check paths above.'; exit 2; }
printf 'Figure5 output: %s\nCUDA_VISIBLE_DEVICES=%s\n' "$OUT" "$CUDA_VISIBLE_DEVICES"
ARGS=(--source "$SOURCE" --suite "$SUITE" --out "$OUT")
if [[ ! -f "$OUT/analysis_plan.json" ]]; then
  "$PYTHON" "$HERE/figure5_steps123.py" freeze "${ARGS[@]}"
fi
"$PYTHON" "$HERE/figure5_steps123.py" export "${ARGS[@]}" --device cuda --seeds 42 123 2026
"$PYTHON" "$HERE/figure5_steps123.py" verify "${ARGS[@]}"
printf '\nSUCCESS: %s/READY_FOR_FRAME_SENSITIVITY.json\n' "$OUT"
