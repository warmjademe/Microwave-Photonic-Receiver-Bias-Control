# BOLT: Selecting the Laser Bias Current in a Microwave Photonic Array Receiver under Thermal Drift

**Budgeted Online Laser Tuning (BOLT)** selects a common bias current for 64 directly modulated lasers in a simulated microwave photonic array receiver. A higher current can strengthen high-frequency modulation, but self-heating can shift the emission wavelength toward a filter edge. BOLT uses board temperature, the received payload waveform and a nominal device model to compare current settings without dedicated pilots. The receiver recovers DQPSK traffic from the combined output.

The repository includes the receiver simulator, the CPU controller, 13 baseline implementations, model weights and the measurements used to evaluate them. Start with the [results](#results) or [replay the recorded decisions](#reproduce-the-tables-and-selected-currents).

## Results

The compact dataset contains **200,000 candidate-current records** representing **12,500 control windows**. The comparison below uses 1,250 screened test windows, each with three payload batches of 47,760 bits. Each controller averaged 36 mA in every block.

**How the test results were obtained.** BOLT was fitted on 160 training receivers. The current [selection record](results/validation_protocol/access_select.json) shows that the only window observations and error counts read during configuration selection came from the 20 validation receivers. After [freezing the configuration](results/validation_protocol/frozen.json), the controller selected currents for 1,250 windows on 20 test receivers. Scoring used the three payload and noise realizations specified in the [protocol](results/validation_protocol/protocol.json). These same 20 receivers and three realizations had been used to compare candidate controllers during earlier development. The table therefore reports a retrospective comparison on those records. The separate continuous-operation experiment below used new receivers and a different window protocol.

| Test controller | Bit errors | Uncoded BER | EVM | Equivalent output SNR |
| --- | ---: | ---: | ---: | ---: |
| Temperature-conditioned network, lowest BER among 13 baselines | 2,310,863 | 1.2903% | 33.373% | 9.532 dB |
| BOLT, validation-selected settings | 2,198,801 | 1.2277% | 33.104% | 9.602 dB |

BOLT made **112,062 fewer bit errors** over 179,100,000 bits, a **4.85% relative reduction**. The three batch reductions were 5.53%, 4.76% and 4.30%. Resampling receivers within optical passband groups gave a 95% bootstrap interval of 1.59% to 8.33% for the pooled relative reduction. BOLT made fewer errors on 13 of 20 receivers. The two-sided signed-rank test on [per-receiver BER](results/validation_protocol/device_errors.csv) gave a Holm-adjusted p-value of 0.0583 across the 13 baseline comparisons. The [validation protocol and results](results/validation_protocol) include the full ranking, ablations, candidate scores, window decisions and uncertainty estimates.

The DML surrogate reached 1.2891% BER when given the same frozen budget allocator as BOLT. BOLT made 4.77% fewer errors in that comparison. Removing combined output power and constellation dispersion, then retraining from the raw inputs, increased BOLT's BER to 1.2533%. [Shared allocator](results/shared_allocator/summary.json) · [Waveform ablation](results/waveform_ablation/summary.json)

In a separate simulation on 20 new receivers, residual heat carried across eight consecutive windows per trajectory. At the same mean current, pooled BER was 3.2561% for BOLT, 3.2395% for the temperature-conditioned network and 3.1335% for constant 36 mA. Each policy received 15,283,200 bits. [Continuous thermal histories](results/continuous_loop/summary.json)

Once observations were available, the controller took **0.425 ms** per decision on average on one CPU core. About 95% of the 3,750 calls finished within **1.950 ms**. The [timing records](results/validation_explanation/time.csv.gz) cover three passes over the same 1,250 test windows.

## Data and inputs

| Split | Separate receivers | Windows | Candidate-current records |
| --- | ---: | ---: | ---: |
| Train | 160 | 10,000 | 160,000 |
| Validation | 20 | 1,250 | 20,000 |
| Test | 20 | 1,250 | 20,000 |

- [Compact dataset](data/compact200k) is the edition used to fit and evaluate controllers. Each split contains pre-decision observations, simulation design fields and outcomes at all 16 integer biases from 25 to 40 mA. A window is an initial condition paired with a requested hold of 60, 120, 300 or 600 s. Each current has 47,760 scored bits per window in the released action table.
- [Fixed grid](data/fixed_grid) preserves the denominator for RQ1, including 22,665 windows with no feasible current. [Four-hold parent](data/four_holds) preserves the eligible and replenished sampling pool. Each retained window has at least one current with at most 2,388 errors and at least one current with a nonzero error count. Individual currents above the 5% threshold stay in the window. Selection sorts eligible windows by design fields and draws one position at random in each equal-length interval with a fixed seed.
- [Two-hold data](data/two_holds) support the motivating figure and the comparisons of current direction. These records and the fixed-grid data serve different scientific questions from the compact dataset.
- Seven pre-decision inputs describe the carrier (3–16 GHz), measured board temperature, its 60 s change, current setting, noisy reference-antenna input power, combined output power and blind constellation dispersion. Optical bandwidth and requested hold time are known configuration values. Injected power, thermal state, transmitted bits and counterfactual errors are offline simulation or scoring quantities. [Training-only auxiliary targets](data/training_aux) support refitting the first component.

The fixed grid spans 16–50 °C and −95 to −89 dBm. Carriers are spaced 1 GHz apart. At 3–10 GHz the temperature and power steps are 1 °C and 2 dB. At 11–16 GHz they are 0.5 °C and 0.5 dB. A width of zero denotes the all-pass control. Finite widths are 50, 75 and 100 GHz. Each hold is sampled at the midpoints of three equal time intervals. Four batches at each midpoint contribute 3,980 scored bits apiece. The same traffic and noise draws are used across currents within a window.

## Methods and evidence

| Research question | Reproduction entry point | Data and results |
| --- | --- | --- |
| RQ1 · Which windows admit a usable bias? | [Fixed grid](tools/audit_grid.py), [sampling](tools/sample_compact.py), [receiver checks](tools/check_simulation.py) | [Fixed grid](data/fixed_grid), [compact sample](data/compact200k) |
| RQ2 · How does BOLT compare with 13 baselines? | [Paired scoring](tools/validation_score.py), [baseline replay](tools/check_baselines.py) | [Window measurements](results/validation_protocol/quality_window.csv.gz), [continuous operation](results/continuous_loop) |
| RQ3 · What does each component contribute? | [Four controller configurations](tools/verify_validation.py) | [Selected currents](results/validation_protocol/actions.csv), [aggregate scores](results/validation_protocol/results.json) |
| RQ4 · How long does bias selection take? | [CPU replay](source-code/validation-explanation/replay_explanation.py) | [BOLT timing](results/validation_explanation/budget_and_timing.json), [baseline timings](results/timing) |
| RQ5 · Which conditions explain the change in errors? | [Decision replay and feature contributions](source-code/rq5-interpretability/reproduce.sh) | [Paired simulations](results/rq5), [model interpretation](results/validation_explanation) |

- The [paired simulation records](results/rq5) include all-current traffic, temperature and passband comparisons. The [interpretability analysis](source-code/validation-explanation) uses the [window-level decisions and outcomes](results/validation_protocol).

- [BOLT](source-code/our-method). Component 1 estimates the relative error cost of all 16 currents using the modeled receiver response and boosted trees. In both all-pass hold-time groups, an extremely randomized tree ensemble contributes 25% of the curve. Component 2 combines these costs with the remaining block budget, a learned table and a regime-specific correction. See the [eight validation-selected settings](results/validation_protocol/frozen.json) and [online implementation](source-code/our-method/controller.py).
- The [baseline CPU records](results/timing), [baseline calibration](results/validation) and [13 baseline scoring records](results/test/baseline_quality.csv.gz) support the comparison. The [earlier release](https://github.com/warmjademe/Microwave-Photonic-Receiver-Bias-Control/tree/3f6af0f203ecaeae15281e363ae0bad7c0e0ccf4) preserves the prior protocol and its freeze.

### Baseline sources and receiver adaptations

Each numbered [implementation](source-code/baselines) requests an integer current between 25 and 40 mA. The comparison applies the same block budget to each method.

| ID | Control strategy | Source and adaptation |
| --- | --- | --- |
| 1 | Temperature lookup | [MAX24002](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX24002.pdf). A 128-entry temperature table stores the lowest-error training current. |
| 2 | Linear temperature feedforward | [LTC5100](https://www.analog.com/media/en/technical-documentation/data-sheets/5100fs.pdf). Fit and quantize the linear temperature coefficient. |
| 3 | Quadratic temperature feedforward | [Yin et al.](https://doi.org/10.1109/LPT.2010.2075924). Fit the bias branch of the quadratic compensation law. |
| 4 | Wavelength feedforward | [DFB laser measurements](https://doi.org/10.1016/j.infrared.2026.106843). Use the ratio of temperature and current tuning coefficients. |
| 5 | DML surrogate | [Two-layer LSTM](https://doi.org/10.1109/JLT.2025.3647350). Predict each current's error cost from the receiver observations. |
| 6 | Temperature-conditioned network | [Thermal conditioning of an optical phased array](https://doi.org/10.1364/OE.516722). Replace camera pixels with receiver observations and predict one current. |
| 7 | Optical Gaussian process | [Optical amplifier response model](https://doi.org/10.1109/LPT.2024.3441110). Fit a shared kernel for 16 current costs on training receivers. |
| 8 | Optical-power feedback | [LTC5100](https://www.analog.com/media/en/technical-documentation/data-sheets/5100fs.pdf). Apply seven updates using a simulated optical-power monitor. |
| 9 | Sweep and Nelder–Mead | [Microring tuning](https://doi.org/10.1109/JQE.2015.2479939). Search over current using measured combined RF power. |
| 10 | DONE | [Photonic beamformer optimization](https://doi.org/10.1109/JLT.2019.2926621). Fit the random-feature surrogate with a budget of 1,000 RF measurements. |
| 11 | Multivariable lookup | Engineering reference. Estimate current costs from progressively finer bins of training observations. |
| 12 | Constant bias | Engineering reference. A fixed 40 mA request translates to a constant 36 mA in the matched-budget comparison. |
| 13 | Photonic Bayesian optimization | [Gao, Zhang and Boning](https://doi.org/10.1109/JLT.2022.3207052). The [authors' implementation](https://github.com/zhengqigao/BayesOpt-JLT2022/blob/0499ccda70b4faf3af137c8324396def7c5d9246/SimpleBO/simplebo.py) uses 40 initial proposals, 100 measurements, LCB coefficient 0.3 and seed 0. Round proposals to integer currents, minimize negative measured RF power and count repeat measurements. |

## Reproduce the tables and selected currents

The commands below run from the repository root on Linux with Python 3.11. The CPU replay uses the numerical weights included in Git. Checksums cover the distributed code, model arrays, data and result records.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum --quiet -c SHA256SUMS
python tools/sample_compact.py
python tools/audit_examples.py
python tools/select_regimes.py
python tools/replay.py
python tools/validation_protocol.py score
python tools/audit_results.py
```

Selection refits the gain-curve candidate on training data and evaluates 63 candidates per stratum on the validation split. Replay reads the resulting freeze and the pre-decision test observations. Scoring reads the paired error counts and error energies after the decisions are recorded. Outputs go to `work/validation_protocol/`. The audit independently reproduces the distributed decisions and paired results. Add `--paper PATH` to check headline values against a manuscript.

The root `SHA256SUMS` verifies the current checkout. The original result files retain the source digests recorded at simulation time. To check a historical script against those digests, use `git show e5f4038:path/to/script` in a full clone. The [selection program](tools/validation_protocol.py) still matches the digest in the [frozen configuration](results/validation_protocol/frozen.json).

The nested [compact dataset manifest](data/compact200k/SHA256SUMS) is the original freeze input. Its first entry refers to the former dataset guide. To verify the entire original compact dataset manifest in a full Git clone while keeping this checkout intact, run:

```sh
python - <<'PY'
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

dataset = Path("data/compact200k")
for line in (dataset / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    path = dataset / name
    content = check_output(["git", "show", f"b61679f:{path}"]) if name == "README.md" else path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch for {path}")
print("Verified compact dataset against the original manifest.")
PY
```

## Reproduce waveforms, fitting and baseline decisions

Compile the blind equalizer once with a C++17 compiler. The simulator selects the seven pre-decision values before applying candidate currents. Test scoring uses separate observed business waveforms.

```sh
sim=source-code/data-generation/frozen/source-code/data-generation
mkdir -p "$sim/_build"
c++ -O3 -std=c++17 -shared -fPIC "$sim/thermal_rx/cma_kernel.cpp" -o "$sim/_build/blind_bias_cma.so"
python source-code/data-generation/bias_passband_dataset/check_kernel.py
python tools/check_simulation.py --split train --index 0
python tools/check_business.py --index 0
```

For fitting, install the additional dependencies. The two proposed components fit on CPU. The refit command writes to a new directory and retains the frozen release models for comparison.

```sh
python -m pip install -r requirements-fit.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/rebuild_aux.py --windows 5 --crossfit
python tools/refit.py work/refitted
python tools/select_regimes.py --models work/refitted
python tools/replay.py --models work/refitted
```

To replay the original baseline decisions, place the [numerical weights for neural baselines 5 and 6](https://github.com/warmjademe/Microwave-Photonic-Receiver-Bias-Control/releases/download/compact200k-cpu-v1/baseline-neural-weights.npz) in `work/`. Their SHA-256 is `bbfb6ba5aa27dac09f8e7c52dc6fae2387374f9492691d53e3a354f1f81917b1`. The optional file contains numerical arrays and loads with pickle disabled. The other baseline inputs are in Git. `python tools/check_baselines.py` verifies one window across all 13 methods. Add `--all` to repeat every search on all 1,250 windows. The Bayesian optimizer makes 100 measurements per window and the DONE search makes 1,000. The original offline training implementations of neural baselines 5 and 6 use CUDA; their reported inference times are CPU times.

The full four-hold parent simulation can also be regenerated with `bash source-code/data-generation/bias_passband_wide/run_pipeline.sh "$(command -v python)"` after compiling the equalizer. This is the compute-intensive path. The release checks above use the published parent records and resynthesize selected windows.

The standalone legacy diagnostics use `MWP_LEGACY_HOST` for the designated computation host. The legacy model diagnostic also reads its model directory from `MWP_LEGACY_MODELS`. The BOLT commands above require neither variable.

## Additional analyses

Run from the repository root in the fitting environment. For single-core comparisons, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`. The continuous-trajectory scripts also need the baseline weights described above.

| Analysis | Reproduction command or script | Published measurements |
| --- | --- | --- |
| Fixed-grid feasibility | `python tools/audit_grid.py` | [All 41,600 windows](data/fixed_grid) |
| Shared allocator | Run `python source-code/shared-allocator-diagnostic/run.py` first with `decide`, then with `score`. | [Paired outcomes](results/shared_allocator) |
| Compact temperature networks | Run `python source-code/compact-temperature-diagnostic/run.py` for `train`, `calibrate`, `decide`, then `score`. | [Model sizes, timings and outcomes](results/compact_temperature) |
| Blind feedback | Run `python tools/blind_feedback.py` for `capture-validation`, `capture-test`, `decide`, then `score`. | [Measured sweeps](results/blind_feedback) |
| Waveform-feature ablation | `python source-code/waveform-ablation/paired_waveform.py --repo . --work work/masked-refit --output work/waveform-ablation`. Repeat with `full_refit_check.py` and a fresh work directory for the full-model control. | [Decisions and errors](results/waveform_ablation) |
| Errors by frame | `python tools/frame_errors.py` | [Frame-level counts](results/frame_errors) |
| Continuous thermal histories | Run the three commands below. | [Per-receiver and pooled results](results/continuous_loop) |
| Device assumptions | `python source-code/physics-sensitivity/sensitivity.py --release . --reference results/rq5/passband_control_all.csv.gz --out work/physics_sensitivity --workers 4` and `python source-code/thermal-parameter-sensitivity/thermal_parameters.py --release . --out work/thermal_parameters --workers 4` | [Receiver and thermal comparisons](results/physics) |
| Model interpretation | `bash source-code/rq5-interpretability/reproduce.sh` | [Decision replay and feature contributions](results/validation_explanation) |

```sh
python source-code/closed-loop/closed_loop.py --weights work/baseline-neural-weights.npz --out work/continuous_loop --history policy
python source-code/closed-loop/closed_loop.py --weights work/baseline-neural-weights.npz --out work/continuous_loop/common36 --history common36
python source-code/closed-loop/compare_histories.py work/continuous_loop
```

## License

See [LICENSE](LICENSE). Baseline 13 includes the upstream [SimpleBO license](source-code/baselines/baseline_13_PhotonicBayesOpt/upstream/LICENSE).
