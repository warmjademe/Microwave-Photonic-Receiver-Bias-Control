# Paired waveform-feature ablation

This analysis tests whether the measured combined RF output power and blind constellation dispersion improve bias selection after both BOLT components are refitted. The reference-antenna input-power estimate, board temperature and its recent change, RF carrier, current setting, passband choice and requested hold remain available.

From the \(10{,}000\) training windows, the ablation computes a single median for each of the two removed observations, then substitutes those constants before the nominal response calculation, learning and budget allocation. It regenerates the out-of-fold error cost curves for budget fitting using splits by training receiver, refits the response models, the tree ensemble and the budget correction, and repeats the original search on the validation receivers. The underlying simulator outputs and the offline training targets are shared between conditions. Test actions are recorded before their three paired traffic outcomes are loaded. The matched full-model positive control refits the complete BOLT with the original waveform measurements and checks the selected validation parameters and test actions against the release.

Use the software environment from the main repository, including its fitting dependencies, and run the scripts with fresh work directories.

~~~bash
python source-code/waveform-ablation/paired_waveform.py --repo . --work work/masked-refit --output work/waveform-ablation
python source-code/waveform-ablation/full_refit_check.py --repo . --work work/full-refit-control --output work/waveform-ablation
~~~

The score is computed on the existing 20 study receivers, 1,250 test windows and 90 matched current-budget blocks. Every block averages exactly 36 mA for both methods. The pair of measured features changes the selected current in 531 windows. Relative to the refitted controller without the measurements, the full controller prevents 45,846 bit errors across 179,100,000 bits. The relative reduction is 2.04% with a 95% paired, passband-stratified device bootstrap interval of 0.31–3.94%. Both measurements enter the ablation together.

The accompanying records in [results/waveform_ablation](../../results/waveform_ablation/) include the two sets of actions, the complete window–batch scores, receiver-level counts, the masked configuration and aggregate statistics. Each relative reduction uses the number of errors in the masked condition as the denominator.

