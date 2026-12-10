# RQ5: Which operating conditions account for the reduction in bit errors?

The default command, `bash source-code/rq5-interpretability/reproduce.sh`, runs the [validation-selected RQ5 analysis](../validation-explanation/README.md) using its frozen window-level decisions. The description below documents the historical same-receiver selection experiment.

This analysis uses the frozen BOLT decisions, the 13 frozen baselines and the same three payload batches as RQ2. Within each window we replay the same bits and noise at all 16 biases (25–40 mA). The 32-versus-40 mA comparison classifies the window. Each controller's reported errors come from its actual chosen bias, with a mean of 36 mA in every budget block.

## Run on Linux

From the repository root, activate the Python environment described in the [main README](../../README.md). The first command uses the [released paired receiver outputs](../../results/rq5). It runs the frozen controller, substitutes the observations, reconstructs the manuscript table and figure coordinates, and checks the numerical outputs against the archived results. The second command also regenerates the receiver waveforms, differential bit decisions and temperature/passband experiments. It requires a C++17 compiler. Both run on CPU and write to separate directories under `work/`.

```sh
bash source-code/rq5-interpretability/reproduce.sh --historical records
bash source-code/rq5-interpretability/reproduce.sh --historical full
```

Set `PYTHON` to choose a Python interpreter, or `RQ5_WORK` to use a different output directory. The native-waveform replay checks 23,739 previously recorded window/current/batch combinations, and the scoring stage reconciles all 63,750 original method/window/batch error counts. The temperature and passband comparisons overlap at 960 error counts which must match exactly. If the equalizer has already been built from the distributed C++ source, set `RQ5_CMA_LIBRARY` to its absolute library path to reuse it. To render Figure 5 from the recalculated coordinates, run `cd work/rq5-records && pdflatex -halt-on-error rq5_passband_plot.tex` with a LaTeX installation containing standalone and PGFPlots.

| Analysis | Code | Recomputed outputs |
| --- | --- | --- |
| Same-window, all-current payload replay | [extend_payload.py](extend_payload.py) | 20 receiver shards with window IDs and three batches of counts and symbol error energies |
| Sources of the net error reduction and rotating held-batch check | [where_errors_change.py](where_errors_change.py) | `where_BOLT_saves_bits.csv`, `regime_selected_current.csv`, `regime_cross_batch.csv` |
| Board temperature and optical filter interventions | [temperature_probe.py](temperature_probe.py), [passband_control.py](passband_control.py) | `temperature_probe_all.csv.gz`, `passband_control_groups.csv` |
| Pre-adjustment input substitutions and budget comparisons | [explain_control.py](explain_control.py), [summarize.py](summarize.py) | `feature_summary.csv`, `physical_groups.csv`, `hold_pairs_summary.csv`, `overview.json` |
| Manuscript table, figure coordinates and reading sensitivities | [check_paper_values.py](check_paper_values.py) | Printed values checked against the archived numerical records |

A window favors one reference current if it makes fewer errors in all three batches and the pooled BER difference is at least 0.1 percentage points. The 60 windows favoring 32 mA account for 4.8% of the 1,250 windows and for 90,211 of the 136,984 net errors prevented relative to the temperature-conditioned network (65.9%). Group membership is determined from paired simulations after reception. In the rotating check, two batches determine membership and the remaining batch supplies the score.

For the paired filter experiment, the same ten virtual devices use their original 50 GHz passband and an ideal all-pass response. Figure 5 uses a 16 GHz carrier, a 600 s hold, and −91 dBm input. Its ordinate is BER at 40 mA minus BER at 32 mA, in percentage points. The average difference at 29 °C is +4.710 points with the finite passband and −0.565 points with the all-pass response. The −89 and −95 dBm cases are included in the CSV. The 5% operating threshold applies when interpreting feasibility; the physical comparison retains all currents and conditions.

The input substitutions replace one observation at a time with a reading from a nearby initial state. The frozen controller reallocates its budget, and the original payload curves score its actions. The manuscript reports the within-device, same-duration analysis. The files also retain the alternate matching rule and the joint substitutions. The three batches contain fresh bits and noise on the same devices used for earlier configuration selection.

Optional Chinese-language diagnostic plots use Matplotlib, fontconfig and Noto Sans CJK SC. After the records run, execute `RQ5_WORK="$PWD/work/rq5-records" python source-code/rq5-interpretability/figures.py` and `RQ5_WORK="$PWD/work/rq5-records" python source-code/rq5-interpretability/mechanism_figure.py` from the repository root. The numerical analysis and the manuscript's inline LaTeX plot do not require these optional dependencies.
