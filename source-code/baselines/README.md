# Baseline implementations

Each numbered directory contains its method, source and the interface used in the receiver study. The CPU evaluation uses the same device splits, budget blocks and traffic across all 13 methods. The validation-derived current offsets are in `results/validation/validation_calibration.json`.

| Numbers | Group | Individual methods |
| --- | --- | --- |
| 1–4 | Temperature calibration and feedforward control | Temperature lookup, linear and quadratic feedforward, DFB wavelength feedforward |
| 5–7 | Offline learned receiver control | DML surrogate, temperature-conditioned neural controller, optical Gaussian process |
| 8 | Optical feedback | Automatic optical-power control |
| 9, 10, 13 | RF-power feedback search | Sweep with Nelder–Mead, DONE, photonic Bayesian optimization |
| 11, 12 | Engineering references | Multivariable lookup, fixed 40 mA request |

`cpu_protocol.py` implements single-window selection, the simulated measurement interface and adjustment to the remaining budget. To fit a direct baseline, run `python source-code/baselines/cpu_protocol.py NUMBER` from the root. The two neural baselines use CUDA for offline fitting and CPU for timed selection. Feedback algorithms run directly on the scalar measurement interface. See the [repository instructions](../../README.md) to replay frozen decisions from the published records and optional numerical weights.
