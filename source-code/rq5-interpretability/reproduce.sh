#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$code_dir/../.." && pwd)"
export BOLT_RELEASE="$root" BOLT_FREEZE="$root/results/validation_protocol"
export BOLT_COUNTERFACTUAL="$root/results/rq5/counterfactual/windows"
export BOLT_TEMPERATURE_INPUTS="$root/results/validation_explanation/temperature_inputs.csv.gz"
export BOLT_EXPLAIN_OUT="${BOLT_EXPLAIN_OUT:-$root/work/validation_explanation}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
if [[ "$#" -gt 0 ]]; then
    echo "Usage: $0" >&2
    exit 2
fi
for script in replay_explanation shapley rotate_groups; do
    "${PYTHON:-python}" "$root/source-code/validation-explanation/$script.py"
done
