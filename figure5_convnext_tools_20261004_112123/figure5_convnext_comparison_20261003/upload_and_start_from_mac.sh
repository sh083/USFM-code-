#!/usr/bin/env bash
# User-authorized upload and launch; no retraining and no modification to frozen runs.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAME="figure5_convnext_comparison_20261003"
ARCHIVE="$HERE/../$NAME.zip"
[[ -f "$ARCHIVE" ]] || { echo "Missing $ARCHIVE"; exit 2; }
GPU="${FIGURE5_GPU:-0}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'FIGURE5_GPU must be one GPU index'; exit 2; }
STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
REMOTE="guozhong@1.tcp.nas.cpolar.cn"
PROJECT="/home/guozhong/mydirectory/USFM-master"
DIGEST="$(shasum -a 256 "$ARCHIVE" | awk '{print $1}')"
printf 'Uploading comparison package, GPU=%s, date=%s\n' "$GPU" "$STAMP"
scp -P 11301 -o ConnectTimeout=15 "$ARCHIVE" "$REMOTE:$PROJECT/figure5_convnext_upload_$STAMP.zip"
ssh -p 11301 -o ConnectTimeout=15 "$REMOTE" bash -s -- "$STAMP" "$GPU" "$DIGEST" <<'REMOTE_SCRIPT'
set -euo pipefail
STAMP="$1"; GPU="$2"; EXPECTED_SHA="$3"
PROJECT="/home/guozhong/mydirectory/USFM-master"
PYTHON="/home/guozhong/miniconda3/envs/USFM/bin/python"
ARCHIVE="$PROJECT/figure5_convnext_upload_$STAMP.zip"
ACTUAL_SHA="$("$PYTHON" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ARCHIVE")"
[[ "$ACTUAL_SHA" == "$EXPECTED_SHA" ]] || { echo 'Upload checksum mismatch'; exit 2; }
DEST="$PROJECT/figure5_convnext_tools_$STAMP"
mkdir "$DEST"
"$PYTHON" -m zipfile -e "$ARCHIVE" "$DEST"
CODE="$DEST/figure5_convnext_comparison_20261003"
mkdir -p "$PROJECT/logs"
LOG="$PROJECT/logs/heart_v18_4_figure5_full_vs_convnext_${STAMP}_gpu${GPU}.log"
CUDA_VISIBLE_DEVICES="$GPU" nohup bash "$CODE/run_server.sh" "$STAMP" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'LAUNCHED_PID=%s\nCODE=%s\nLOG=%s\n' "$PID" "$CODE" "$LOG"
printf 'Completion marker: %s/checkpoints/heart_v18_4_figure5_full_vs_convnext_%s/COMPLETE.json\n' "$PROJECT" "$STAMP"
printf 'View log: tail -n 60 -f "%s"\n' "$LOG"
echo 'Launch does not mean completion. Three baseline reproduction checks and paired analysis must all pass.'
REMOTE_SCRIPT
