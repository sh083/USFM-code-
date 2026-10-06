#!/usr/bin/env bash
# Run this on the user's Mac terminal: upload AND start the authorized three steps.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAME="heart_v18_4_figure5_steps123_20261002"
ARCHIVE="$HERE/$NAME.zip"
[[ -f "$ARCHIVE" ]] || ARCHIVE="$HERE/../$NAME.zip"
[[ -f "$ARCHIVE" ]] || { echo "Missing archive: $NAME.zip"; exit 2; }
GPU="${FIGURE5_GPU:-0}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'FIGURE5_GPU must be one GPU index'; exit 2; }
STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
REMOTE="guozhong@1.tcp.nas.cpolar.cn"
PROJECT="/home/guozhong/mydirectory/USFM-master"
REMOTE_ZIP="$PROJECT/figure5_steps123_upload_$STAMP.zip"
DIGEST="$(shasum -a 256 "$ARCHIVE" | awk '{print $1}')"
printf 'Uploading and launching on GPU %s; date=%s\n' "$GPU" "$STAMP"
scp -P 11301 -o ConnectTimeout=15 "$ARCHIVE" "$REMOTE:$REMOTE_ZIP"
# Every interpolated argument is a fixed safe path, a numeric timestamp/index or a SHA256 digest.
ssh -p 11301 -o ConnectTimeout=15 "$REMOTE" bash -s -- "$STAMP" "$GPU" "$DIGEST" <<'REMOTE_SCRIPT'
set -euo pipefail
STAMP="$1";GPU="$2";EXPECTED_SHA="$3"
PROJECT="/home/guozhong/mydirectory/USFM-master"
PYTHON="/home/guozhong/miniconda3/envs/USFM/bin/python"
ARCHIVE="$PROJECT/figure5_steps123_upload_$STAMP.zip"
DEST="$PROJECT/figure5_tools_$STAMP"
[[ -x "$PYTHON" ]] || { echo 'USFM Python missing'; exit 2; }
ACTUAL_SHA="$("$PYTHON" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$ARCHIVE")"
[[ "$ACTUAL_SHA" == "$EXPECTED_SHA" ]] || { echo 'Upload checksum mismatch'; exit 2; }
mkdir "$DEST"
"$PYTHON" -m zipfile -e "$ARCHIVE" "$DEST"
CODE="$DEST/heart_v18_4_figure5_steps123_20261002"
mkdir -p "$PROJECT/logs"
LOG="$PROJECT/logs/heart_v18_4_figure5_steps123_${STAMP}_gpu${GPU}.log"
CUDA_VISIBLE_DEVICES="$GPU" nohup bash "$CODE/run_steps123.sh" "$STAMP" > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'LAUNCHED_PID=%s\nCODE=%s\nLOG=%s\n' "$PID" "$CODE" "$LOG"
printf 'Check progress: tail -n 60 -f "%s"\n' "$LOG"
printf 'Completion marker: %s/checkpoints/heart_v18_4_figure5_steps123_%s/READY_FOR_FRAME_SENSITIVITY.json\n' "$PROJECT" "$STAMP"
printf 'Launch is not completion; the marker is created only after all three seeds pass.\n'
REMOTE_SCRIPT
