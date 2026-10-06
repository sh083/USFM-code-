#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STAMP="${1:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
[[ "$STAMP" =~ ^[0-9]{8}_[0-9]{6}$ ]] || { echo 'Use YYYYMMDD_HHMMSS'; exit 2; }
PROJECT="/home/guozhong/mydirectory/USFM-master"
PYTHON="${FIGURE5_PYTHON:-/home/guozhong/miniconda3/envs/USFM/bin/python}"
SOURCE="${FIGURE4_SOURCE:-$PROJECT/heart_v18_4_figure4_suite_20260925_235249}"
SUITE="${FIGURE4_SUITE:-$PROJECT/checkpoints/heart_v18_4_figure4_20260925_235249}"
FULL_CACHE="${FIGURE5_FULL_CACHE:-$PROJECT/checkpoints/heart_v18_4_figure5_steps123_20261002_221026}"
BASELINE_CACHE="$PROJECT/checkpoints/heart_v18_4_figure5_convnext_frames_$STAMP"
RESULTS="$PROJECT/checkpoints/heart_v18_4_figure5_full_vs_convnext_$STAMP"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
[[ -x "$PYTHON" && -f "$SUITE/frozen.json" && -f "$FULL_CACHE/READY_FOR_FRAME_SENSITIVITY.json" ]] || { echo 'Missing Python, frozen suite or Full cache'; exit 2; }
"$PYTHON" -c 'import numpy,pandas,matplotlib,torch,threadpoolctl'
"$PYTHON" - "$HERE" "$FULL_CACHE" <<'CHECK_FULL'
import hashlib,json,sys
from pathlib import Path
code,cache=map(Path,sys.argv[1:])
expected=json.loads((code/'comparison_reference.json').read_text())
actual=hashlib.sha256((cache/'READY_FOR_FRAME_SENSITIVITY.json').read_bytes()).hexdigest()
if actual!=expected['full_gate_sha256']:
    raise SystemExit('Full cache gate differs from the original Figure5 input; resolve provenance before inference.')
print('Original Full cache gate identity confirmed.',flush=True)
CHECK_FULL
printf 'Baseline frame cache: %s\nComparison results: %s\nGPU: %s\n' "$BASELINE_CACHE" "$RESULTS" "$CUDA_VISIBLE_DEVICES"
ARGS=(--source "$SOURCE" --suite "$SUITE" --out "$BASELINE_CACHE")
if [[ ! -f "$BASELINE_CACHE/analysis_plan.json" ]]; then
  "$PYTHON" "$HERE/baseline_export.py" freeze "${ARGS[@]}"
fi
"$PYTHON" "$HERE/baseline_export.py" export "${ARGS[@]}" --device cuda --seeds 42 123 2026
"$PYTHON" "$HERE/baseline_export.py" verify "${ARGS[@]}"
if [[ -f "$RESULTS/COMPLETE.json" ]]; then
  echo "Existing completed comparison: $RESULTS/COMPLETE.json"
  exit 0
fi
if [[ -d "$RESULTS" ]]; then
  echo 'Previous comparison directory is incomplete. Preserve it and use a new RESULTS path when running run_comparison.py manually.'
  exit 2
fi
"$PYTHON" "$HERE/run_comparison.py" --full-cache "$FULL_CACHE" --baseline-cache "$BASELINE_CACHE" --suite "$SUITE" --out "$RESULTS"
printf '\nSUCCESS: %s/COMPLETE.json\nNotebook: %s/Figure5_Full_vs_ConvNeXt.ipynb\n' "$RESULTS" "$RESULTS"
