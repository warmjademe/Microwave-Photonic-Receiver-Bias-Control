# Pilot-free bias control for a microwave photonic receiver

This repository contains the simulator, CPU controller and window-level measurements for *BOLT: Selecting the Laser Bias for Thermal Drift Compensation in a Pilot-Free Microwave Photonic Receiver with a Finite Optical Passband*. BOLT sets one common bias for 64 directly modulated lasers. The receiver recovers DQPSK traffic from their combined output. Increasing the current can improve modulation efficiency while moving the emission wavelength farther from the passband center.

## Results

The compact dataset contains **200,000 candidate-current records** representing **12,500 control windows**. The regression weights use 160 training receivers. On a separate set of 20 validation receivers, the current release selects the grouping and its settings by total bit errors. It freezes those choices before computing the 1,250 test decisions and scoring three paired payload and noise realizations per window. This evaluation replays the receivers and payload records used in earlier comparisons of candidate controllers. Every tested budget block averaged 36 mA.

| Test controller | Bit errors | Uncoded BER | EVM | Equivalent output SNR |
| --- | ---: | ---: | ---: | ---: |
| Temperature-conditioned network, lowest BER among 13 baselines | 2,310,863 | 1.2903% | 33.373% | 9.532 dB |
| BOLT, validation-selected settings | 2,198,801 | 1.2277% | 33.104% | 9.602 dB |

BOLT made **112,062 fewer bit errors** over 179,100,000 bits, a **4.85% relative reduction**. The three batch reductions were 5.53%, 4.76% and 4.30%. A paired bootstrap that resampled receivers within each optical passband gave a 95% interval of 1.59% to 8.33%. The [validation protocol and results](results/validation_protocol) include the full ranking, ablations, candidate scores, window decisions and uncertainty estimates.

The DML surrogate reached 1.2891% BER when given the same frozen budget allocator as BOLT. BOLT made 4.77% fewer errors in that comparison. Removing combined output power and constellation dispersion, then retraining from the raw inputs, increased BOLT's BER to 1.2533%. [Shared allocator](results/shared_allocator/summary.json) · [Waveform ablation](results/waveform_ablation/summary.json)

In a separate simulation on 20 new receivers, residual heat carried across eight consecutive windows per trajectory. At the same mean current, pooled BER was 3.2561% for BOLT, 3.2395% for the temperature-conditioned network and 3.1335% for constant 36 mA. Each policy received 15,283,200 bits. [Continuous thermal histories](source-code/closed-loop/README.md)

The frozen controller used a mean of **0.425 ms** and a 95th percentile of **1.950 ms** per decision over three passes on one CPU core. The [timings and interpretation results](results/validation_explanation) include 3,750 individual calls, the paired budget-policy replay and the model's predicted preference between 32 and 40 mA.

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

## Methods and evidence

- The [paired simulation records](results/rq5) include all-current traffic, temperature and passband comparisons. The [interpretability analysis](source-code/validation-explanation) uses the [window-level decisions and outcomes](results/validation_protocol).

- [BOLT](source-code/our-method). Component 1 estimates the relative error cost of all 16 currents using the modeled receiver response and boosted trees. In both all-pass hold-time groups, an extremely randomized tree ensemble contributes 25% of the curve. Component 2 combines these costs with the remaining block budget, a learned table and a regime-specific correction. See the [eight validation-selected settings](results/validation_protocol/frozen.json) and [online implementation](source-code/our-method/controller.py).
- [Thirteen baseline implementations](source-code/baselines). Methods 1–4 implement temperature calibration and physical feedforward control, 5–7 use offline learning, 8 uses optical-power feedback, 9, 10 and 13 search using RF-power measurements, and 11–12 are engineering references. Each method directory documents its source and interface adaptation. The fixed 40 mA reference requests 40 mA and executes 36 mA under the matched budget.
- The [baseline CPU records](results/timing), [baseline calibration](results/validation) and [13 baseline scoring records](results/test/baseline_quality.csv.gz) support the comparison. The [earlier release](https://github.com/warmjademe/Microwave-Photonic-Receiver-Bias-Control/tree/3f6af0f203ecaeae15281e363ae0bad7c0e0ccf4) preserves the prior selection protocol, its freeze and the corresponding reproduction commands. See the [evidence map](AUDIT.md).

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

## License

See [LICENSE](LICENSE). Baseline 13 includes the upstream [SimpleBO license](source-code/baselines/baseline_13_PhotonicBayesOpt/upstream/LICENSE).
