# RQ5 receiver and traffic comparisons

From the repository root, run `bash source-code/rq5-interpretability/reproduce.sh` with the release Python environment activated. This calls the [decision-explanation scripts](../validation-explanation/README.md) and reproduces the statistics for the validation-selected controller, the 32-versus-40 mA comparisons, and the conditional budget replay. Generated files are written under `work/validation_explanation/`.

The simulator utilities in this folder also support independent waveform checks. `extend_payload.py` regenerates the three traffic batches for all currents and checks the recorded receiver outputs. `temperature_probe.py` and `passband_control.py` hold device and noise draws fixed while changing temperature and optical passband. Their [paired receiver outputs](../../results/rq5) are separate from the controller fit.
