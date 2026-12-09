#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
project="$(cd ../../.. && pwd)"
record_dir="$project/偏置控制实验结果/宽温无导频偏置_四时长"
mkdir -p "$record_dir" "$project/dataset"
exec 9>"$record_dir/pipeline.lock"
flock -n 9 || { echo 'Pipeline is already active.'; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin="${1:-python3}"
dest="$project/dataset/bias_passband_200_wide16_50_v1"
stage=init
failure() { printf '%s %s\n' "$(date -Is)" "$stage" > "$record_dir/failure.txt"; }
trap failure ERR
if [ ! -d "$dest" ]; then
    stage=grid
    flock -x "$record_dir/grid.lock" "$python_bin" -u simulate_wide.py --workers 20
    stage=supplement
    "$python_bin" -u balance_wide.py --workers 20
    stage=spacing
    if [ ! -s "$record_dir/spacing_check.csv" ]; then
        flock -x "$record_dir/spacing.lock" bash -c '[ -s "$1/spacing_check.csv" ] || "$2" -u spacing_check.py' _ "$record_dir" "$python_bin"
    fi
    stage=publish
    "$python_bin" -u publish_wide.py
fi
stage=verify
"$python_bin" -u verify_wide.py
(cd "$dest" && sha256sum --quiet -c SHA256SUMS)
date -Is > "$record_dir/complete.txt"

