# Pilot-free bias control for a microwave photonic receiver

This repository contains the simulator, device-disjoint dataset, CPU controller and window-level measurements for the study *Thermal Drift Compensation in a Pilot-Free Microwave Photonic Receiver: Laser Bias Selection with a Finite Optical Passband*. The controller sets one common bias for 64 directly modulated lasers. The receiver recovers DQPSK traffic from their combined output. Increasing the current can improve modulation efficiency while moving a laser farther from its optical passband.

## Results

The compact dataset contains **200,000 candidate-current records**, representing **12,500 control windows**. Each test strategy processes the same 1,250 windows on 20 held-out receivers, with an average bias of 36 mA in each budget block. Three traffic realizations contribute 179,100,000 scored bits per strategy.

| Test controller | Bit errors | Uncoded BER | EVM | Equivalent output SNR |
| --- | ---: | ---: | ---: | ---: |
| Temperature-conditioned network, lowest BER among 13 baselines | 2,185,370 | 1.2202% | 32.984% | 9.634 dB |
| Proposed two-component controller | 2,170,997 | 1.2122% | 32.975% | 9.636 dB |

The proposed controller made **14,373 fewer bit errors**, a **0.66% relative reduction** on test traffic. The paired 95% interval across receivers was −2.95% to 4.70%. The **4.84%** reduction used during model selection was measured on four additional **validation** payloads. Mean CPU decision latency was **0.564 ms** for the proposed controller and **8.84 ms** for the temperature-conditioned network. Timings start after observations and measurement interfaces are ready.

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

- [Proposed method](source-code/our-method). Component 1 predicts a relative error-cost curve over all 16 currents from the receiver response and gradient-boosted trees. Component 2 uses a training-derived cost table and a fitted linear correction to allocate the remaining bias. The deployed selector runs on CPU. [Frozen numerical models](models) include the direct-regression control used for ablation.
- [Thirteen baseline implementations](source-code/baselines). Methods 1–4 implement temperature calibration and physical feedforward control, 5–7 use offline learning, 8 uses optical-power feedback, 9, 10 and 13 search using RF-power measurements, and 11–12 are engineering references. Each method directory documents its source and interface adaptation. The fixed 40 mA reference requests 40 mA and executes 36 mA under the matched budget.
- [Receiver and sampling code](source-code/data-generation), [mechanism checks](results/physics), [validation results](results/validation), [test quality and ablations](results/test) and [CPU timing](results/timing). Run numbers denote repeated inference or different payloads as specified in the [evidence map](AUDIT.md).

## Reproduce the tables and selected currents

The commands below run from the repository root on Linux with Python 3.11. The CPU replay uses the numerical weights included in Git. Checksums cover the distributed code, model arrays, data and result records.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum --quiet -c SHA256SUMS
python tools/sample_compact.py
python tools/audit_examples.py
python tools/audit_results.py
python tools/replay.py
```

To compare the figure and table cells directly to the Chinese LaTeX manuscript, pass `--paper /path/to/main-中文.tex` to `audit_examples.py` and `audit_results.py`. The timing check recomputes statistics from recorded single-core measurements. Running the selector on another CPU will give different latency.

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
python tools/replay.py --models work/refitted
```

To replay the original baseline decisions, place the [numerical weights for neural baselines 5 and 6](https://github.com/warmjademe/Microwave-Photonic-Receiver-Bias-Control/releases/download/compact200k-cpu-v1/baseline-neural-weights.npz) in `work/`. Their SHA-256 is `bbfb6ba5aa27dac09f8e7c52dc6fae2387374f9492691d53e3a354f1f81917b1`. The optional file contains numerical arrays and loads with pickle disabled. The other baseline inputs are in Git. `python tools/check_baselines.py` verifies one window across all 13 methods. Add `--all` to repeat every search on all 1,250 windows. The Bayesian optimizer makes 100 measurements per window and the DONE search makes 1,000. The original offline training implementations of neural baselines 5 and 6 use CUDA; their reported inference times are CPU times.

The full four-hold parent simulation can also be regenerated with `bash source-code/data-generation/bias_passband_wide/run_pipeline.sh "$(command -v python)"` after compiling the equalizer. This is the compute-intensive path. The release checks above use the published parent records and resynthesize selected windows.

## License

See [LICENSE](LICENSE). Baseline 13 includes the upstream [SimpleBO license](source-code/baselines/baseline_13_PhotonicBayesOpt/upstream/LICENSE).
