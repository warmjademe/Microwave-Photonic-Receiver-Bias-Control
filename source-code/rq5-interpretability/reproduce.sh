#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$code_dir/../.." && pwd)"
if [[ "${1:-}" != "--historical" ]]; then
    export BOLT_RELEASE="$root" BOLT_FREEZE="$root/results/validation_protocol"
    export BOLT_COUNTERFACTUAL="$root/results/rq5/counterfactual/windows"
    export BOLT_TEMPERATURE_INPUTS="$root/results/validation_explanation/temperature_inputs.csv.gz"
    export BOLT_EXPLAIN_OUT="${BOLT_EXPLAIN_OUT:-$root/work/validation_explanation}"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    if [[ "$#" -gt 0 ]]; then
        echo "Usage: $0 [--historical records|full]" >&2
        exit 2
    fi
    for script in replay_explanation shapley rotate_groups; do
        "${PYTHON:-python}" "$root/source-code/validation-explanation/$script.py"
    done
    exit
fi
shift
mode=${1:-records}
case "$mode" in
    records|full) ;;
    *) echo "Usage: $0 [records|full]" >&2; exit 2 ;;
esac
export RQ5_WORK="${RQ5_WORK:-$root/work/rq5-$mode}"
export PYTHONPATH="$root/source-code/our-method:$root/tools${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python_bin="${PYTHON:-python}"
mkdir -p "$RQ5_WORK"
RQ5_WORK="$(cd "$RQ5_WORK" && pwd)"
cd "$code_dir"
if [[ "$mode" == full ]]; then
    sim="$root/source-code/data-generation/frozen/source-code/data-generation"
    mkdir -p "$sim/_build"
    if [[ -n "${RQ5_CMA_LIBRARY:-}" ]]; then
        cp "$RQ5_CMA_LIBRARY" "$sim/_build/blind_bias_cma.so"
    else
        "${CXX:-c++}" -O3 -std=c++17 -shared -fPIC "$sim/thermal_rx/cma_kernel.cpp" -o "$sim/_build/blind_bias_cma.so"
    fi
    "$python_bin" extend_payload.py
    "$python_bin" temperature_probe.py
    "$python_bin" passband_control.py
else
    mkdir -p "$RQ5_WORK/counterfactual/windows"
    cp "$root"/results/rq5/counterfactual/windows/*.npz "$RQ5_WORK/counterfactual/windows/"
    cp "$root"/results/rq5/{temperature_probe_all,passband_control_all}.csv.gz "$RQ5_WORK/"
    "$python_bin" passband_control.py --from-records
fi
for stage in explain_control summarize where_errors_change check_paper_values; do
    "$python_bin" "$stage.py"
done
