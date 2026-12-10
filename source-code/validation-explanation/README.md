# BOLT decision explanations on the evaluation windows

These scripts use the configuration in `results/validation_protocol/frozen.json`. The online controller is checked against all 1,250 frozen actions, and its response estimates against all 20,000 frozen current costs, before the budget replay uses payload outcomes. `temperature_inputs.csv.gz` contains the three sets of pre-action observations for 150 matched physical interventions and their observed 40-minus-32 mA BER contrasts. Model predictions are computed afresh. Positive gaps favor 32 mA. The frozen settings and the two-current interpretation use BER percentage points.

From the public repository root, in the environment listed by the release:

```sh
export BOLT_RELEASE="$PWD"
export BOLT_FREEZE="$PWD/results/validation_protocol"
export BOLT_COUNTERFACTUAL="$PWD/results/rq5/counterfactual/windows"
export BOLT_TEMPERATURE_INPUTS="$PWD/results/validation_explanation/temperature_inputs.csv.gz"
export BOLT_EXPLAIN_OUT="$PWD/work/validation_explanation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python source-code/validation-explanation/replay_explanation.py
python source-code/validation-explanation/shapley.py
python source-code/validation-explanation/rotate_groups.py
```

The timer requires Linux with affinity support. Absolute timings vary with the host and workload. `time.csv.gz` contains monotonic-clock measurements in nanoseconds. `suffix_replay.csv.gz` changes one decision and replays the frozen policy on the remainder of that block. Some such suffixes overlap. The median illustration is the window ID with the smallest distance to the median net saving among suffixes with more errors in the first window and fewer overall (ID order breaks ties). `shapley_summary.csv` reports mean absolute contributions across observations within each retrospective group. Two disjoint training-device backgrounds and a 32-neighbor conditional calculation are included. The held-batch grouping in `rotated_groups.csv` uses only the other two batches to assign groups.
